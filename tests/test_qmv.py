"""
Check the 3-bit matvec kernels against the fp64 reference.

python tests/test_qmv.py

"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gptq_orig_kernel import orig
from inference_testing_commons import generate_random_layer, reference, pack3


def main():
    print("Finished building kernels, now testing them...")

    for K, N in [(4096, 4096), (4096, 12288), (4096, 16384), (16384, 4096)]:
        q, scales, zeros, x = generate_random_layer(K, N)
        mat = pack3(q)
        ref = reference(q, scales, zeros, x)

        y = torch.zeros(N, device="cuda")    # float32, and the kernel ADDS into it, so start from 0
        orig.vecquant3matmul_faster(x, mat, y, scales, zeros)

        err = ((y - ref).abs().max() / ref.abs().max()).item()
        print(f"orig {K:5d} -> {N:<5d}  rel err {err:.1e}")

if __name__ == "__main__":
    main()