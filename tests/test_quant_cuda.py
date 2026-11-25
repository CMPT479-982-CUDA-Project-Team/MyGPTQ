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


def gptq_hinv(H: torch.Tensor, percdamp: float = 0.01) -> torch.Tensor:
    """Same Hinv as gptq_core.GPTQ.quantize (dead columns, dampening, upper Cholesky of H^-1)."""
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    idx = torch.arange(H.shape[0], device=H.device)
    H[idx, idx] += percdamp * torch.mean(torch.diag(H))
    H = torch.cholesky_inverse(torch.linalg.cholesky(H))
    return torch.linalg.cholesky(H, upper=True).contiguous()  # upper=True returns a transposed view


def test_gptq_quant_4bit_v0():
    torch.manual_seed(0)
    # odd sizes cover partial row tiles and a partial last batch
    for rows, cols, nsamples in [(13, 200, 512), (768, 768, 2048), (1024, 4096, 4096)]:
        layer = torch.nn.Linear(cols, rows, bias=False, device="cuda")
        X = torch.randn(nsamples, cols, device="cuda")
        X[:, ::7] *= 4  # uneven feature scales, like real activations
        W = layer.weight.data.clone()

        gptq = GPTQ(layer)
        gptq.add_batch(X.unsqueeze(0))
        H = gptq.H.clone()
        quantizer = Quantizer(4)
        gptq.quantize(quantizer)  # reference (blocksize 128, no groups, no act-order)
        scale, zero = gptq.group_params[0]
        ref_codes = to_codes(gptq.Q, QuantParams(scale, zero), 15)

        W_in = W.clone()
        codes = quant_cuda.gptq_quant_4bit_v0(W, scale.contiguous(), zero.contiguous(), gptq_hinv(H))
        assert torch.equal(W, W_in), "kernel must not modify its input weight"

        match = (codes == ref_codes).float().mean().item()
        deq = scale * (codes.float() - zero)
        rtn = scale * (to_codes(W, QuantParams(scale, zero), 15).float() - zero)
        err = lambda Q: ((Q - W) @ X.t()).pow(2).sum().item()  # GPTQ objective ||(W - Q) X||^2
        e_ref, e_cuda, e_rtn = err(gptq.Q), err(deq), err(rtn)
        print(f"  {rows}x{cols}: codes match {match:.5f}, objective cuda {e_cuda:.4g} "
              f"/ ref {e_ref:.4g} / rtn {e_rtn:.4g}")
        # fp32 summation order differs, so a few codes near a rounding boundary may flip
        assert match > 0.999, f"too many code mismatches at {rows}x{cols}"
        assert abs(e_cuda - e_ref) / e_ref < 1e-3, f"objective differs from reference at {rows}x{cols}"
    print("test_gptq_quant_4bit_v0: OK")


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA GPU required"
    test_unpack_4bit()
    test_gptq_quant_4bit_v0()
