# MyGPTQ

CUDA course project

# Setup

**1. Install uv (if it's not already installed)**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**2. Initialize virtual environment**

```bash
uv venv --python 3.12 --managed-python .venv
uv pip install --python .venv -r requirements.txt --index-strategy unsafe-best-match
```

See [docs/environment.md](docs/environment.md) for more information.

**3. Build the custom CUDA kernels**

Kernel sources are in `csrc/`. This builds the `quant_cuda` extension into `src/`. Re-run it after editing `csrc/`.

```bash
source .venv/bin/activate           # puts ninja on PATH (parallel builds)
python setup_cuda.py build_ext --inplace
python tests/test_quant_cuda.py     # checks the kernels against the PyTorch reference
```

By default it builds for the GPU in the current machine. To target other GPUs, set e.g. `TORCH_CUDA_ARCH_LIST="8.6;12.0"`.
