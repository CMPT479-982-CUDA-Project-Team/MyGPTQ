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

# Inference Kernels

```
MyGPTQ/
├── csrc/
│   └── qmv_kernel.cu  # our 3-bit quantized matrix-vector kernel
├── src/
│   ├── gptq_orig_kernel.py # builds the original GPTQ 3-bit kernel (vecquant3matmul_faster) as the baseline
│   ├── inference_testing_commons.py  # random test layers, and pack3 (the kernel's 3-bit layout ) 
│   └── quant_pack.py # loads a simple-gptq-v1 checkpoint (safetensors + quant_config.json) into QuantLinear layers [To be changed to match current saving mechanism]
├── tests/
│   └── test_qmv.py  # Test the implementation correctness of custom kernels vs pytorch implementaiton
├── bench/
│   ├── bench_kernel.py    
│   ├── bench_model.py   
│   └── engine.py  # our OPT decode loop: with static KV cache, v2_orig linears with fused relu/residual
└── third_party/
    └── gptq_orig/ # unmodified sources of the original GPTQ CUDA kernels
```

## Running the tests and benchmarks


**1. Correctness test**

```bash
python tests/test_qmv.py
```

Runs the kernels on the four OPT-6.7B layer shapes (4096→4096, 4096→12288, 4096→16384, 16384→4096) and prints the relative error against an fp64 reference. 

**2. Kernel benchmark**

```bash
python bench/bench_kernel.py
```

For each layer shape, prints the median time (µs), the achieved bandwidth (GB/s) and its share of the GPU's peak bandwidth.

**3. Model benchmark**

```bash
python bench/bench_model.py
```

Loads the 3-bit OPT-6.7B, replaces its quantized layers with ones that call the kernel

## Adding a new inference kernel

Example: adding `qmv_v2`. Every kernel takes the same inputs:

**1. Write the kernel and its launcher in [csrc/qmv_kernel.cu](csrc/qmv_kernel.cu)**
- Look at `qmv_v0` and `qmv_v0_kernel`

**2. Bind it in [csrc/quant_cuda.cpp](csrc/quant_cuda.cpp)**

Add the declaration under 
`// ---- 3-bit qmv launchers ----` and an `m.def` under `// 3-bit qmv`:

**3. Rebuild**

```bash
python setup_cuda.py build_ext --inplace
```

**4. Register it in [tests/test_qmv.py](tests/test_qmv.py) and [bench/bench_kernel.py](bench/bench_kernel.py)**

Add it to `KERNELS` in both files. If its arguments differ from v0's (`..., threads`), add a branch where the kernel is called, as `v1` has for `--kpb`:

**5. (Optional) Use it in the model benchmark**
In [bench/bench_model.py](bench/bench_model.py), subclass 