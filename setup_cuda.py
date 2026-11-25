"""Build the custom CUDA kernels as the `quant_cuda` Python extension.

    source .venv/bin/activate          # ninja must be on PATH for parallel builds
    python setup_cuda.py build_ext --inplace

The compiled module lands in src/ (next to the scripts that import it), so `import quant_cuda` works
when running from src/. Re-run the command after editing anything in csrc/.

GPU architecture: by default torch builds for the GPUs visible at build time. To build for other
machines (e.g. CSIL), set TORCH_CUDA_ARCH_LIST, e.g. TORCH_CUDA_ARCH_LIST="8.6;12.0".
Layout follows setup_cuda.py from the original GPTQ repo.
"""
from pathlib import Path

from setuptools import setup
from torch.utils import cpp_extension

ROOT = Path(__file__).resolve().parent
CSRC = Path("csrc")  # setuptools requires sources relative to setup.py

sources = sorted(str(p.relative_to(ROOT)) for p in (ROOT / CSRC).iterdir() if p.suffix in (".cpp", ".cu"))

setup(
    name="quant_cuda",
    package_dir={"": "src"},  # makes build_ext --inplace put the .so into src/
    ext_modules=[
        cpp_extension.CUDAExtension(
            name="quant_cuda",
            sources=sources,
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "--use_fast_math", "-lineinfo"],  # -lineinfo: source lines in Nsight Compute
            },
        )
    ],
    cmdclass={"build_ext": cpp_extension.BuildExtension},
)
