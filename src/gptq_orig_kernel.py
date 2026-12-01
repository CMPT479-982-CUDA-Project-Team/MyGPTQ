"""JIT-build the original GPTQ 3-bit matvec kernel (vecquant3matmul_faster) as the baseline.

Sources are vendored, unmodified, in third_party/gptq_orig/ (Apache-2.0, see its LICENSE).
Built on first import and cached by torch; `from gptq_orig_kernel import orig`.
"""
from pathlib import Path

from torch.utils.cpp_extension import load

ORIG_DIR = Path(__file__).resolve().parent.parent / "third_party" / "gptq_orig"

orig = load(name="gptq_orig",
            sources=[str(ORIG_DIR / "quant_cuda.cpp"), str(ORIG_DIR / "quant_cuda_kernel.cu")],
            extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-lineinfo"])
