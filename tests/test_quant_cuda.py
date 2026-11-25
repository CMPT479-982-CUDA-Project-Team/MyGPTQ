"""Check the quant_cuda extension against the PyTorch reference in quant_common.

    python setup_cuda.py build_ext --inplace
    python tests/test_quant_cuda.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import quant_cuda  # noqa: E402
from quant_common import QuantizedWeight, pack_4bit_quantized_weight, unpack_4bit_quantized_weight  # noqa: E402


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


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA GPU required"
    test_unpack_4bit()
