"""Shared helpers for testing and benchmarking the 3-bit matvec kernels:
random layers, the fp64 reference result, and packing into the original GPTQ kernel's 3-bit layout."""

import torch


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
