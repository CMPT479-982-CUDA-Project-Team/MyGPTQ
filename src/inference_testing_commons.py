"""Shared helpers for testing and benchmarking the matvec kernels: random layers, the fp64 reference result,
and packing for both 3 and  4bits kernels.
"""
import torch

from quant_common import QuantizedWeight, pack_4bit_quantized_weight


def generate_random_layer(K, N):
    q = torch.randint(0, 8, (K, N), device="cuda") # 3-bit codes
    scales = torch.rand(N, device="cuda") * 0.02 + 0.002  # one scale per output column
    zeros = torch.randint(0, 8, (N,), device="cuda").float() * scales  # zero point
    x = torch.randn(K, device="cuda").half() # input vector
    return q, scales, zeros, x

def reference(q, scales, zeros, x):
    W = scales.double() * q.double() - zeros.double()   # (K, N) real weights
    return x.double() @ W # (N,), in fp64

def pack3(q):
    K, N = q.shape
    v = q.to(torch.int64).view(K // 32, 32, N)   # groups of 32 rows: v[:, j] is code j of each group

    # word 0: codes 0-9, plus the low 2 bits of code 10 at bits 30-31
    w0 = sum(v[:, j] << (3 * j) for j in range(10)) | (v[:, 10] << 30)

    # word 1: the 3rd bit of code 10 at bit 0, codes 11-20, low bit of code 21 at bit 31
    w1 = ((v[:, 10] >> 2) & 1) | sum(v[:, 11 + j] << (3 * j + 1) for j in range(10)) | (v[:, 21] << 31)

    # word 2: the top 2 bits of code 21 at bits 0-1, codes 22-31 
    w2 = ((v[:, 21] >> 1) & 3) | sum(v[:, 22 + j] << (3 * j + 2) for j in range(10))

    w = torch.stack([w0, w1, w2], 1) & 0xFFFFFFFF      # (K/32, 3, N); keep only the low 32 bits
    w = torch.where(w >= 2 ** 31, w - 2 ** 32, w)       # reinterpret as signed int32
    return w.view(K // 32 * 3, N).to(torch.int32).contiguous()


# ---- 4-bit: the repo's saved format ----
# QuantizedLinearLayerPacked4 stores (N, K/2) uint8, 2 codes per byte, high nibble = even column.
def generate_random_layer4(K, N):
    """No groups for now: one scale/zero per output row (n_groups = 1, g_idx all 0)."""
    codes = torch.randint(0, 16, (N, K), dtype=torch.uint8, device="cuda")  # 4-bit codes, one row per output
    scales = torch.rand(N, 1, device="cuda") * 0.02 + 0.002
    zeros = torch.randint(0, 16, (N, 1), device="cuda").float()             # zero point, as a code (not * scale)
    g_idx = torch.zeros(K, dtype=torch.long, device="cuda")                 # group of each input column
    x = torch.randn(K, device="cuda").half()
    return codes, scales, zeros, g_idx, x

def pack4(codes):
    """(N, K) uint8 codes -> (N, K/8) int32: the exact bytes of a saved checkpoint, seen as words."""
    qw = QuantizedWeight(codes=codes, scale=None, zero=None, g_idx=None)
    return pack_4bit_quantized_weight(qw).codes.contiguous().view(torch.int32)

def reference4(codes, scales, zeros, g_idx, x):
    W = QuantizedWeight(codes=codes, scale=scales.double(), zero=zeros.double(), g_idx=g_idx).dequantize()
    return W.double() @ x.double()   # (N,), in fp64
