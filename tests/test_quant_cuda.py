"""Check the quant_cuda extension against the PyTorch reference in quant_common.

    python setup_cuda.py build_ext --inplace
    python tests/test_quant_cuda.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import quant_cuda  # noqa: E402
from quant_common import (QuantizedWeight, QuantParams, pack_4bit_quantized_weight,  # noqa: E402
                          to_codes, unpack_4bit_quantized_weight)
from gptq_core import GPTQ, Quantizer  # noqa: E402


def test_unpack_4bit():
    torch.manual_seed(0)
    for rows, cols in [(1, 2), (7, 10), (768, 3072), (4096, 11008)]:
        codes = torch.randint(0, 16, (rows, cols), dtype=torch.uint8, device="cuda")
        qw = QuantizedWeight(codes=codes, scale=None, zero=None, g_idx=None)
        packed = pack_4bit_quantized_weight(qw).codes.contiguous()

        out = quant_cuda.unpack_4bit(packed)
        ref = unpack_4bit_quantized_weight(pack_4bit_quantized_weight(qw)).codes
        assert torch.equal(out, codes), f"mismatch vs original codes at {rows}x{cols}"
        assert torch.equal(out, ref), f"mismatch vs PyTorch unpack at {rows}x{cols}"
    print("test_unpack_4bit: OK")


def test_dequant_4bit_half():
    torch.manual_seed(0)
    for rows, cols, group_size, act_order in [(7, 10, -1, False), (768, 3072, 128, False), (4096, 11008, -1, False),
                                              (1024, 4096, 128, True)]:
        codes = torch.randint(0, 16, (rows, cols), dtype=torch.uint8, device="cuda")
        n_groups = 1 if group_size == -1 else cols // group_size
        scale = torch.rand(rows, n_groups, device="cuda") * 0.02 + 1e-3
        zero = torch.randint(0, 16, (rows, n_groups), device="cuda").float()
        g_idx = torch.arange(cols, device="cuda") // (cols if group_size == -1 else group_size)
        if act_order:
            g_idx = g_idx[torch.randperm(cols, device="cuda")]  # groups in permuted column order
        qw = QuantizedWeight(codes=codes, scale=scale, zero=zero, g_idx=g_idx)
        packed = pack_4bit_quantized_weight(qw).codes.contiguous()

        out = quant_cuda.dequant_4bit_half(packed, scale, zero, g_idx)
        ref = qw.dequantize().to(torch.half)
        assert torch.equal(out, ref), f"mismatch vs QuantizedWeight.dequantize() at {rows}x{cols} g{group_size}"
    print("test_dequant_4bit_half: OK")


def gptq_hinv(H: torch.Tensor, percdamp: float = 0.01) -> torch.Tensor:
    """Same Hinv as gptq_core.GPTQ.quantize (dead columns, dampening, upper Cholesky of H^-1)."""
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    idx = torch.arange(H.shape[0], device=H.device)
    H[idx, idx] += percdamp * torch.mean(torch.diag(H))
    H = torch.cholesky_inverse(torch.linalg.cholesky(H))
    return torch.linalg.cholesky(H, upper=True).contiguous()  # upper=True returns a transposed view


GPTQ_VERSIONS = ["v0", "v1"]  # quant_cuda.gptq_quant_4bit_{version} / gptq_quant_4bit_{version}_groups


def test_gptq_quant_4bit(version):
    gptq_quant_4bit = getattr(quant_cuda, f"gptq_quant_4bit_{version}")
    torch.manual_seed(0)
    # odd sizes cover partial row tiles and a partial last batch
    for (rows, cols, nsamples), sym in [(shape, sym) for sym in (False, True)
                                        for shape in [(13, 200, 512), (768, 768, 2048), (1024, 4096, 4096)]]:
        layer = torch.nn.Linear(cols, rows, bias=False, device="cuda")
        X = torch.randn(nsamples, cols, device="cuda")
        X[:, ::7] *= 4  # uneven feature scales, like real activations
        W = layer.weight.data.clone()

        gptq = GPTQ(layer)
        gptq.add_batch(X.unsqueeze(0))
        H = gptq.H.clone()
        quantizer = Quantizer(4, sym)  # symmetric grids come from Python, the kernel just uses them
        gptq.quantize(quantizer)  # reference (blocksize 128, no groups, no act-order)
        scale, zero = gptq.group_params[0]
        ref_codes = to_codes(gptq.Q, QuantParams(scale, zero), 15)

        W_in = W.clone()
        codes = gptq_quant_4bit(W, scale.contiguous(), zero.contiguous(), gptq_hinv(H))
        assert torch.equal(W, W_in), "kernel must not modify its input weight"

        match = (codes == ref_codes).float().mean().item()
        deq = scale * (codes.float() - zero)
        rtn = scale * (to_codes(W, QuantParams(scale, zero), 15).float() - zero)
        err = lambda Q: ((Q - W) @ X.t()).pow(2).sum().item()  # GPTQ objective ||(W - Q) X||^2
        e_ref, e_cuda, e_rtn = err(gptq.Q), err(deq), err(rtn)
        print(f"  {rows}x{cols}{' sym' if sym else ''}: codes match {match:.5f}, objective cuda {e_cuda:.4g} "
              f"/ ref {e_ref:.4g} / rtn {e_rtn:.4g}")
        # fp32 summation order differs, so a few codes near a rounding boundary may flip
        assert match > 0.999, f"too many code mismatches at {rows}x{cols}"
        assert abs(e_cuda - e_ref) / e_ref < 1e-3, f"objective differs from reference at {rows}x{cols}"
    print(f"test_gptq_quant_4bit_{version}: OK")


def test_gptq_quant_4bit_groups(version):
    gptq_quant_4bit_groups = getattr(quant_cuda, f"gptq_quant_4bit_{version}_groups")
    torch.manual_seed(0)
    group_size = 128  # the kernel's only supported group size (= lazy batch size)
    # 200 columns: the last group is partial (72 columns)
    for (rows, cols, nsamples), sym in [(shape, sym) for sym in (False, True)
                                        for shape in [(13, 200, 512), (768, 768, 2048), (1024, 4096, 4096)]]:
        layer = torch.nn.Linear(cols, rows, bias=False, device="cuda")
        X = torch.randn(nsamples, cols, device="cuda")
        X[:, ::7] *= 4  # uneven feature scales, like real activations
        W = layer.weight.data.clone()

        gptq = GPTQ(layer)
        gptq.add_batch(X.unsqueeze(0))
        H = gptq.H.clone()
        gptq.quantize(Quantizer(4, sym), groupsize=group_size)  # reference (blocksize 128, groups of 128)
        ref_scale = torch.cat([s for s, _ in gptq.group_params], dim=1)  # [rows, n_groups]
        ref_zero = torch.cat([z for _, z in gptq.group_params], dim=1)
        g_idx = torch.arange(cols, device="cuda") // group_size
        ref_codes = to_codes(gptq.Q, QuantParams(ref_scale[:, g_idx], ref_zero[:, g_idx]), 15)

        W_in = W.clone()
        codes, scale, zero = gptq_quant_4bit_groups(W, gptq_hinv(H), sym)
        assert torch.equal(W, W_in), "kernel must not modify its input weight"
        assert scale.shape == ref_scale.shape and zero.shape == ref_zero.shape

        match = (codes == ref_codes).float().mean().item()
        # Grids are fitted on the error-compensated weights. After a code flips (fp32 rounding boundary), the
        # rest of that row legitimately diverges, and so do its later grids. So compare grids strictly only
        # for groups fitted before the row's first code mismatch, and require most groups to match overall.
        mismatch = codes != ref_codes
        first_mismatch_col = torch.where(mismatch.any(1), mismatch.int().argmax(1), cols)  # [rows]
        group_start_col = torch.arange(scale.shape[1], device="cuda") * group_size
        before_flip = group_start_col[None, :] <= first_mismatch_col[:, None]  # [rows, n_groups]
        scale_rel_all = (scale - ref_scale).abs() / ref_scale
        scale_rel = scale_rel_all[before_flip].max().item()
        zero_match = (zero == ref_zero)[before_flip].float().mean().item()
        groups_match = (scale_rel_all < 1e-4).float().mean().item()
        # each flip makes the rest of its row diverge (a long row can then differ in hundreds of codes), so count
        # divergence events (rows with a flip) instead of mismatched codes. Symmetric grids have more of them: each
        # group's extreme weight sits exactly on the -7.5 rounding tie, where a one-ULP difference decides the code.
        rows_flipped = mismatch.any(1).float().mean().item()
        deq = scale[:, g_idx] * (codes.float() - zero[:, g_idx])
        err = lambda Q: ((Q - W) @ X.t()).pow(2).sum().item()  # GPTQ objective ||(W - Q) X||^2
        e_ref, e_cuda = err(gptq.Q), err(deq)
        print(f"  {rows}x{cols} g{group_size}{' sym' if sym else ''}: codes match {match:.5f}, rows with a flip {rows_flipped:.4f}, "
              f"groups match {groups_match:.5f}, "
              f"before first flip: max scale rel diff {scale_rel:.2e}, zeros match {zero_match:.5f}, "
              f"objective cuda {e_cuda:.4g} / ref {e_ref:.4g}")
        assert rows_flipped < 0.05, f"too many rows diverge from reference at {rows}x{cols}"
        assert scale_rel < 1e-4, f"scales differ from reference at {rows}x{cols}"
        assert zero_match == 1.0, f"zeros differ from reference at {rows}x{cols}"
        assert abs(e_cuda - e_ref) / e_ref < 1e-3, f"objective differs from reference at {rows}x{cols}"
    print(f"test_gptq_quant_4bit_{version}_groups: OK")


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA GPU required"
    test_unpack_4bit()
    test_dequant_4bit_half()
    for version in GPTQ_VERSIONS:
        test_gptq_quant_4bit(version)
        test_gptq_quant_4bit_groups(version)
