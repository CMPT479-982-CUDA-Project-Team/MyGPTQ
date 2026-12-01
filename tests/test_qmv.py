"""
Check the 3-bit matvec kernels against the fp64 reference.

python tests/test_qmv.py --kernel v0

"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import quant_cuda
from gptq_orig_kernel import orig
from inference_testing_commons import generate_random_layer, reference, pack3


def main():
    print("Finished building kernels, now testing them...")
    KERNELS = {"orig": orig.vecquant3matmul_faster,
                "v0": quant_cuda.qmv_v0,
                "v1": quant_cuda.qmv_v1,
                "v2": quant_cuda.qmv_v2,
                "v2_orig": quant_cuda.qmv_v2_orig,
                }
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel", default="v0", choices=KERNELS)
    parser.add_argument("--threads", type=int, default=256)
    parser.add_argument("--kpb", type=int, default = 512)
    args = parser.parse_args()
    kernel_fn = KERNELS[args.kernel]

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
