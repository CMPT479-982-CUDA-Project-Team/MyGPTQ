"""
Check the 3-bit matvec kernels against the fp64 reference.

python tests/test_qmv.py --kernel v0
python tests/test_qmv.py --bits 4 --kernel v2_4 --threads 128 --kpb 256

"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import quant_cuda
from gptq_orig_kernel import orig
from inference_testing_commons import generate_random_layer, reference, pack3
from inference_testing_commons import generate_random_layer4, reference4, pack4


def main():
    print("Finished building kernels, now testing them...")
    KERNELS = {"orig": orig.vecquant3matmul_faster,
                "v0": quant_cuda.qmv_v0,
                "v1": quant_cuda.qmv_v1,
                "v2": quant_cuda.qmv_v2,
                "v2_orig": quant_cuda.qmv_v2_orig,
                "v2_4": quant_cuda.qmv4_v2,   # 4-bit, use with --bits 4
                "v2_orig_4": quant_cuda.qmv4_v2_orig,   # 4-bit, v2_orig (lookup table, half2 math)
                }
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel", default="v0", choices=KERNELS)
    parser.add_argument("--threads", type=int, default=256)
    parser.add_argument("--kpb", type=int, default = 512)
    parser.add_argument("--bits", type=int, default=3, choices=[3, 4])
    args = parser.parse_args()
    kernel_fn = KERNELS[args.kernel]

    if args.bits == 4:   # weights in the repo's saved format, viewed as (N, K/8) int32, 8 codes per word
        for K, N in [(4096, 4096), (4096, 12288), (4096, 16384), (16384, 4096)]:
            codes, scales, zeros, g_idx, x = generate_random_layer4(K, N)
            words = pack4(codes)
            ref = reference4(codes, scales, zeros, g_idx, x)
            y = torch.zeros(N, device="cuda")    # the kernel ADDS into y, so start from 0
            if args.kernel in {"v2_4", "v2_orig_4"}:
                bias = torch.randn(N, device="cuda").half()
                y = y.half()
                workspace = torch.zeros(16384, device="cuda")
                counter = torch.zeros(16384, dtype=torch.int32, device="cuda")
                kernel_fn(x, words, y, scales, zeros, bias, workspace, counter, args.threads, args.kpb)
                ref += bias
            else:
                kernel_fn(x, words, y, scales, zeros, args.threads)
            err = ((y - ref).abs().max() / ref.abs().max()).item()
            print(f"4bit {args.kernel} {K:5d} -> {N:<5d}  rel err {err:.1e}")
        return

    for K, N in [(4096, 4096), (4096, 12288), (4096, 16384), (16384, 4096)]:
        q, scales, zeros, x = generate_random_layer(K, N)
        mat = pack3(q)
        ref = reference(q, scales, zeros, x)
        y = torch.zeros(N, device="cuda")    # the kernel ADDS into y, so start from 0
        if args.kernel == "orig":
            kernel_fn(x, mat, y, scales, zeros)
        elif args.kernel == "v1":
            kernel_fn(x, mat, y, scales, zeros, args.threads, args.kpb)
        elif args.kernel in {"v2", "v2_orig"}:
            bias = torch.randn(N, device="cuda").half()
            y= y.half()
            workspace = torch.zeros(16384, device="cuda")
            counter = torch.zeros(16384, dtype=torch.int32, device="cuda")
            kernel_fn(x, mat, y, scales, zeros, bias, workspace, counter, args.threads, args.kpb)
            ref += bias

        else:
            kernel_fn(x, mat, y, scales, zeros, args.threads)
        err = ((y - ref).abs().max() / ref.abs().max()).item()
        print(f"{args.kernel} {K:5d} -> {N:<5d}  rel err {err:.1e}")


if __name__ == "__main__":
    main()
