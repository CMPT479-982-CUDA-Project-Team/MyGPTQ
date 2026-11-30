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

# FP16 baselines of the unquantized models (appends to results/c4_ppl.csv)
python src/run_c4_ppl.py                                       # 125m, 350m, 1.3b, 2.7b
python src/run_c4_ppl.py --models 125m 1.3b                    # pick sizes
python src/run_c4_ppl.py --models 125m --nsamples-eval 4 --nsamples-train 4   # smoke test
```
