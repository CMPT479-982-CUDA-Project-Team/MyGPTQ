import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import quant_cuda
from gptq_orig_kernel import orig
from inference_testing_commons import pack3, generate_random_layer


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

    props = torch.cuda.get_device_properties(0)
    l2 = props.L2_cache_size
    print(f"{props.name}: {props.multi_processor_count} SMs, L2 {l2 / 2**20:.0f} MB, Peak GPS {props.memory_clock_rate * 2 * props.memory_bus_width / 8 / 1e6:.0f} GB/s")
    peak_gps = props.memory_clock_rate * 2 * props.memory_bus_width / 8 / 1e6


    # Testing the original kernel on every shape
    for name, (K, N) in SHAPES.items():
        q, scales, zeros, x = generate_random_layer(K, N)
        mat = pack3(q)
        weight_bytes = mat.numel() * 4
        n_copies = max(2, math.ceil(4 * l2 / weight_bytes)) # making sure size of matrix is bigger than L2 cache
        mats = [mat.clone() for _ in range(n_copies)]
        y = torch.zeros(N, device="cuda")
        us = time_us(lambda i: orig.vecquant3matmul_faster(x, mats[i % n_copies], y, scales, zeros))
        gbs = weight_bytes / us / 1e3
        print(f"orig {name:4s} {K:5d} -> {N:<5d}  {us:6.1f} us  {gbs:4.0f} GB/s  "
            f"{100 * gbs / peak_gps:3.0f}% of spec")
        del mats

if __name__ == "__main__":
    main()