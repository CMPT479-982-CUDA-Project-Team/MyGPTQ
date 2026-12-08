import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import quant_cuda
from gptq_orig_kernel import orig
from inference_testing_commons import pack3, generate_random_layer
from inference_testing_commons import pack4, generate_random_layer4

'''
python bench/bench_kernel.py --kernel orig
for t in 32 64 128 256; do python bench/bench_kernel.py --kernel v0 --threads $t; done

for t in 32 64 128 256; do for k in 128 256 512; do   python bench/bench_kernel.py --kernel v1 --threads $t --kpb $k; done; done

python bench/bench_kernel.py --kernel v2 --threads 64 --kpb 256
python bench/bench_kernel.py --kernel v2 --threads 128 --kpb 256
for k in 128 512 1024; do python bench/bench_kernel.py --kernel v2 --threads 128 --kpb $k; done

for t in 128 256 512 1024; do for k in 256 512 1024; do python bench/bench_kernel.py --kernel v2_orig --threads $t --kpb $k; done; done


'''

def time_us(fn, n_iter=200, n_rep=20):
    """First order function, takes a kernela function
    and returns the median time in microseconds for n_iter calls"""

    for i in range(10): # warm-up
        fn(i)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    times = []
    for _ in range(n_rep):
        start.record()
        for i in range(n_iter):
            fn(i)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000 / n_iter)   # ms for n_iter calls -> us per call
    return np.median(times)


def main():
    # shapes of the 6.7B model's layers, in (K, N) format
    SHAPES = {"qkvo": (4096, 4096), "qkv": (4096, 12288), "fc1": (4096, 16384), "fc2": (16384, 4096)}

    KERNELS = {"orig": orig.vecquant3matmul_faster,
               "v0": quant_cuda.qmv_v0,
               "v1": quant_cuda.qmv_v1,
               "v2": quant_cuda.qmv_v2,
               "v2_orig": quant_cuda.qmv_v2_orig,
               "v2_4": quant_cuda.qmv4_v2,   
               "v2_orig_4": quant_cuda.qmv4_v2_orig}   
    parser = argparse.ArgumentParser()
    parser.add_argument("--kernel", default="v0", choices=KERNELS)
    parser.add_argument("--threads", type=int, default=256)
    parser.add_argument("--kpb", type=int, default=512)
    parser.add_argument("--bits", type=int, default=3, choices=[3, 4])
    args = parser.parse_args()
    kernel_fn = KERNELS[args.kernel]

    print(f"Testing kernel {args.kernel} with threads {args.threads} and kpb {args.kpb}")

    props = torch.cuda.get_device_properties(0)
    l2 = props.L2_cache_size
    print(f"{props.name}: {props.multi_processor_count} SMs, L2 {l2 / 2**20:.0f} MB, Peak GPS {props.memory_clock_rate * 2 * props.memory_bus_width / 8 / 1e6:.0f} GB/s")
    peak_gps = props.memory_clock_rate * 2 * props.memory_bus_width / 8 / 1e6

    if args.bits == 4:   # the 4-bit kernels (v2_4, v2_orig_4), same timing and output as the 3-bit loop below
        for name, (K, N) in SHAPES.items():
            codes, scales, zeros, g_idx, x = generate_random_layer4(K, N)
            words = pack4(codes).t().contiguous()   # (K/8, N): transposed, the layout the 4-bit kernels read
            weight_bytes = words.numel() * 4
            n_copies = max(2, math.ceil(4 * l2 / weight_bytes)) # making sure size of matrix is bigger than L2 cache
            mats = [words.clone() for _ in range(n_copies)]
            bias = torch.randn(N, device="cuda").half()
            y = torch.zeros(N, device="cuda").half()
            workspace = torch.zeros(16384, device="cuda")
            counter = torch.zeros(16384, dtype=torch.int32, device="cuda")
            us = time_us(lambda i: kernel_fn(x, mats[i % n_copies], y, scales, zeros, bias, workspace, counter, args.threads, args.kpb))
            gbs = weight_bytes / us / 1e3
            print(f"4bit {args.kernel} {name:4s} {K:5d} -> {N:<5d}  {us:6.1f} us  {gbs:4.0f} GB/s  "
                f"{100 * gbs / peak_gps:3.0f}% of spec")
            del mats
        return

    # Testing the kernel on every shape
    for name, (K, N) in SHAPES.items():
        q, scales, zeros, x = generate_random_layer(K, N)
        mat = pack3(q)
        weight_bytes = mat.numel() * 4
        n_copies = max(2, math.ceil(4 * l2 / weight_bytes)) # making sure size of matrix is bigger than L2 cache
        mats = [mat.clone() for _ in range(n_copies)]
        y = torch.zeros(N, device="cuda")
        if args.kernel == "orig":   # the original kernel has a fixed block size, no threads argument
            us = time_us(lambda i: kernel_fn(x, mats[i % n_copies], y, scales, zeros))
        elif args.kernel == "v1":
            us = time_us(lambda i: kernel_fn(x, mats[i % n_copies], y, scales, zeros, args.threads, args.kpb))
        elif args.kernel in {"v2", "v2_orig"}:
            bias = torch.randn(N, device="cuda").half()
            y= y.half()
            workspace = torch.zeros(16384, device="cuda")
            counter = torch.zeros(16384, dtype=torch.int32, device="cuda")
            us = time_us(lambda i: kernel_fn(x, mats[i % n_copies], y, scales, zeros, bias, workspace, counter, args.threads, args.kpb))
        else:
            us = time_us(lambda i: kernel_fn(x, mats[i % n_copies], y, scales, zeros, args.threads))
        gbs = weight_bytes / us / 1e3

        print(f"{args.kernel} {name:4s} {K:5d} -> {N:<5d}  {us:6.1f} us  {gbs:4.0f} GB/s  "
            f"{100 * gbs / peak_gps:3.0f}% of spec")
        del mats

if __name__ == "__main__":
    main()
