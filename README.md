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

# Usage

All commands run from the repo root with the virtual environment active (`source .venv/bin/activate`).
The models are OPT sizes (`125m`, `350m`, `1.3b`, `2.7b`, or a full HF id). Calibration and evaluation use C4.

## Quantization

`gptq_quantize.py` and `rtn_quantize.py` share these options (see `add_common_cli_args` in `src/run_utils.py`). Each
(model, bits) run is saved to `output/<model>_<method>_w<bits>_g<groupsize>[_sym][_act]/` (`model.pt` + `info.json`).
With `--eval`, train/val PPL is measured right after quantizing and appended to `results/quant_c4_ppl.csv`.

```bash
# GPTQ (--method torch | cuda_v0 | cuda_v1, default torch)
python src/gptq_quantize.py                                    # 125m..2.7b, 4/3 bits
python src/gptq_quantize.py --models 125m --bits 4 --eval      # quantize + train/val C4 PPL
python src/gptq_quantize.py --models 125m --bits 4 --nsamples-train 8 --nsamples-eval 4 --eval  # smoke test
python src/gptq_quantize.py --models 125m --bits 16 4 --eval   # 16 = FP16 baseline (no quant)
python src/gptq_quantize.py --models 125m --bits 4 --method cuda_v1 --groupsize 128 --eval     # CUDA kernel, groups of 128

# Round-to-nearest baseline (per-row only)
python src/rtn_quantize.py --models 125m --bits 4 --eval
```

Other useful options: `--sym`, `--act-order` (GPTQ torch path only), `--offload-acts` / `--sequential-eval` for models
that don't fit on the GPU, and `--profile`, which prints the time spent in each part of the pipeline and saves
`profile.json` (Chrome trace, open in https://ui.perfetto.dev) to the run folder.

## Evaluation

```bash
# Load saved quantized models and measure C4 train/val PPL (appends to results/quant_c4_ppl.csv)
python src/evaluate.py output/opt-125m_gptq_cuda_v1_w4_g-1
python src/evaluate.py output/*_w4_* --nsamples-eval 4         # several runs; quick check
python src/evaluate.py output/opt-2.7b_gptq_torch_w4_g-1 --sequential --no-train  # block by block, val only
python src/evaluate.py output/opt-6.7b_gptq_cuda_v1_w4_g128 --no-train --no-dequant-kernel  # old PyTorch dequantize path, for timing

# FP16 baselines of the unquantized models (appends to results/c4_ppl.csv)
python src/run_c4_ppl.py                                       # 125m, 350m, 1.3b, 2.7b
python src/run_c4_ppl.py --models 125m 1.3b                    # pick sizes
python src/run_c4_ppl.py --models 125m --nsamples-eval 4 --nsamples-train 4   # smoke test
```

The saved models use `QuantizedLinearLayerPacked4` (4-bit codes packed two per byte). Its forward pass rebuilds the
fp16 weight on every call with the `quant_cuda.dequant_4bit_half` kernel (`csrc/quant_cuda_kernel.cu`), then runs a
normal fp16 matmul. The kernel gives the same values as `QuantizedWeight.dequantize()`, about 2x faster end to end
(OPT-6.7B g128, 64 val windows: 46 s -> 22 s, same PPL). `--no-dequant-kernel` (on `evaluate.py`, and on
`gptq_quantize.py` / `rtn_quantize.py` for `--eval`) switches back to the PyTorch unpack + dequantize path, so the two
can be compared. Rebuild the extension (`python setup_cuda.py build_ext --inplace`) after pulling this change.


# Inference Kernels

```
MyGPTQ/
├── csrc/
│   ├── qmv_kernel.cu  # our 3-bit quantized matrix-vector kernels: qmv_v0, qmv_v1, qmv_v2, qmv_v2_orig
│   ├── qmv4_kernel.cu # our 4-bit kernels: qmv4_v2, qmv4_v2_orig
│   └── quant_cuda.cpp # Python bindings (thread / k_per_block defaults of each kernel)
├── src/
│   ├── gptq_orig_kernel.py # builds the original GPTQ 3-bit kernel (vecquant3matmul_faster) as the baseline
│   ├── inference_testing_commons.py  # random test layers, and pack3 (the kernel's 3-bit layout ) 
│   └── quant_pack.py 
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
python tests/test_qmv.py --kernel v2_orig   # one 3-bit kernel: orig, v0, v1, v2, v2_orig (default v0)
python tests/test_qmv.py --kernel v2_orig_4 --bits 4  # one 4-bit kernel: v2_4, v2_orig_4
python tests/test_qmv.py --kernel v1 --threads 128 --kpb 256   # another launch setting
```

Runs one kernel on the four OPT-6.7B layer shapes (4096→4096, 4096→12288, 4096→16384, 16384→4096) and prints the relative error against an fp64 reference. 

**2. Kernel benchmark**

```bash
python bench/bench_kernel.py --kernel orig                          # the original GPTQ kernel (fixed block size)
python bench/bench_kernel.py --kernel v0 --threads 128
python bench/bench_kernel.py --kernel v1 --threads 128 --kpb 256
python bench/bench_kernel.py --kernel v2 --threads 128 --kpb 256
python bench/bench_kernel.py --kernel v2_orig --threads 256 --kpb 512
python bench/bench_kernel.py --bits 4 --kernel v2_4 --threads 128 --kpb 256          # 4-bit kernels
python bench/bench_kernel.py --bits 4 --kernel v2_orig_4 --threads 512 --kpb 1024
```

**3. Model benchmark**

```bash
python bench/bench_model.py --layer orig                            # 3-bit OPT-6.7B on the original kernel
python bench/bench_model.py --layer adjLinearV2Orig                 # ... on our v2_orig (also adjLinearV1, adjLinear = v2)
python bench/bench_model.py --bits 4 --layer adjLinearV2Orig4       # 4-bit OPT-6.7B on our v2_orig (also adjLinear4 = v2)
python bench/bench_model.py --bits 3 --layer orig --model facebook/opt-2.7b --ckpt output/opt-2.7b_gptq_cuda_v1_w3_g-1   # another model
```


**4. Our decoding engine**

```bash
python bench/engine.py                                              # 3-bit OPT-6.7B
python bench/engine.py --bits 4                                     # 4-bit OPT-6.7B
python bench/engine.py --bits 3 --model facebook/opt-2.7b --ckpt output/opt-2.7b_gptq_cuda_v1_w3_g-1
```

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
