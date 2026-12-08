# MyGPTQ

**CMPT 479 / 982 — GPU Architecture & Programming Course Project**

GPU-accelerated post-training weight quantization (**GPTQ** & **RTN**) and **3-bit / 4-bit quantized inference** for Hugging Face OPT language models (`OPT-125M` through `OPT-30B`), with custom CUDA kernels, memory/timing telemetry, and C4 perplexity evaluation.

All reproduction instructions below have been verified end-to-end on SFU CSIL lab workstations (**NVIDIA RTX 2000 Ada Generation**, 16 GB VRAM, `sm_89`, 31 GiB CPU RAM, NVIDIA driver `595.x` / CUDA `13.2+`, `nvcc 13.3`, no root access required).

---

## Repository Structure

```text
MyGPTQ/
├── pyproject.toml / uv.lock / .python-version   # Reproducible Python 3.12 + PyTorch cu132 environment (uv)
├── setup_cuda.py                                # Builds csrc/*.{cpp,cu} into src/quant_cuda*.so
├── csrc/
│   ├── quant_cuda.cpp                           # pybind11 bindings for all quantization & inference kernels
│   ├── quant_cuda_kernel.cu                     # 4-bit GPTQ kernels (v0, v1), unpack_4bit, dequant_4bit_half
│   ├── qmv_kernel.cu                            # 3-bit quantized matvec kernels (qmv_v0, v1, v2, v2_orig)
│   └── qmv4_kernel.cu                           # 4-bit coalesced quantized matvec kernels (qmv4_v2, qmv4_v2_orig)
├── src/
│   ├── gptq_quantize.py                         # Main GPTQ CLI (--method torch | cuda_v0 | cuda_v1)
│   ├── rtn_quantize.py                          # Round-to-nearest (RTN) baseline CLI
│   ├── evaluate.py                              # C4 train/val PPL evaluation on saved checkpoints
│   ├── run_c4_ppl.py                            # Unquantized FP16 baseline C4 PPL sweep
│   ├── gptq_core.py                             # PyTorch GPTQ (Tensor-Core torch.addmm + cholesky_inverse_upper)
│   ├── quant_common.py                          # Block driver, 4-bit packing, meta+mmap loader, QuantizedLinearLayerPacked4
│   ├── run_utils.py                             # Shared CLI, sweep driver, CSV/JSON/profiler integration
│   ├── profiler.py                              # CUDA-event GPU/CPU profiler + NVTX + Perfetto trace output
│   ├── benchmarkutils.py                        # Background VRAM / CPU RAM sampler & atomic TimingCSV
│   ├── data_c4.py / eval_ppl.py                 # C4 shard loader/cache and whole-GPU / block-by-block PPL eval
│   ├── opt_model_utils.py                       # Fast OPT model loader & decoder adapter
│   ├── gptq_orig_kernel.py                      # JIT wrapper for unmodified original GPTQ 3-bit kernel
│   ├── inference_testing_commons.py             # Random layer generator, fp64 reference, 3-bit pack3 layout
│   └── quant_pack.py                            # Loader for legacy simple-gptq-v1 safetensors checkpoints
├── bench/
│   ├── bench_kernel.py                          # Isolated 3-bit QMV kernel latency (µs) & bandwidth (% peak)
│   ├── bench_model.py                           # Batch-1 Hugging Face decoding (ms/token & 128-token PPL)
│   └── engine.py                                # Custom OPT decode engine (static KV cache + fused ReLU/residual)
├── tests/
│   ├── test_quant_cuda.py                       # Verifies unpack_4bit, dequant_4bit_half, and GPTQ v0/v1 vs PyTorch
│   ├── test_qmv.py                              # Verifies 3-bit & 4-bit QMV inference kernels vs fp64 reference
│   └── test_benchmarkutils.py                   # Unit tests for QuantizationTracker and TimingCSV
├── third_party/gptq_orig/                       # Unmodified original GPTQ CUDA kernel baseline
├── results/
│   ├── quantization_log/                        # Recorded CSIL quantization timing, memory, and PPL CSVs
│   └── decode_log/                              # Recorded CSIL batch-1 decoding logs (OPT-6.7B, 13B, 30B)
└── docs/                                        # Environment notes, architecture docs, and presentation slides
```

---

## 1. CSIL Environment Setup (No Root Required)

### Step 1: Install `uv` (if not already installed)
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

### Step 2: Create the reproducible Python 3.12 + PyTorch `cu132` environment
Python version (`3.12`), PyTorch `2.14.1+cu132`, and all pinned packages are locked in [pyproject.toml](pyproject.toml), [uv.lock](uv.lock), and [.python-version](.python-version). No extra index flags are needed:

```bash
uv sync --managed-python
```

> **Note:** `uv` installs a managed CPython 3.12 (including `Python.h`, so `python3-dev` is not needed) into `.venv` (~5.7 GB). See [docs/environment.md](docs/environment.md) for driver/CUDA details.

### Step 3: Build the custom CUDA extension (`quant_cuda`)
Always build on the target machine before running any scripts (and re-run after editing anything in `csrc/`):

```bash
uv run python setup_cuda.py build_ext --inplace
```

This compiles `csrc/*.{cpp,cu}` into `src/quant_cuda*.so` for the local GPU (`sm_89` on CSIL RTX 2000 Ada). To target multiple architectures, set e.g. `TORCH_CUDA_ARCH_LIST="8.9;12.0"`.

### Step 4: Configure local `/tmp` storage on CSIL (strongly recommended)
CSIL `/home` is mounted over shared NFS (tight user quotas and ~55 MB/s read bandwidth). Because Hugging Face loads `.safetensors` via lazy `mmap`, keeping caches on NFS causes network page faults *inside* quantization timing loops and risks filling your home quota on `6.7B`–`30B` models. Local NVMe `/tmp` has ~450–500 GB free:

```bash
export HF_HOME=/tmp/$USER/hf_cache
export UV_CACHE_DIR=/tmp/$USER/uv_cache   # optional, if home quota is tight before `uv sync`
```

Check that the GPU is idle before timing runs:
```bash
nvidia-smi
```

---

## 2. Quick Verification (Correctness Tests & Smoke Test)

Run these first (~1–2 minutes) to confirm the build and CUDA kernels work cleanly:

```bash
# 1. Unit tests for VRAM/CPU memory tracker & CSV writer
uv run python -m unittest -v tests/test_benchmarkutils.py

# 2. Quantization & dequantization CUDA kernels vs PyTorch reference
uv run python tests/test_quant_cuda.py

# 3. 3-bit and 4-bit QMV inference kernels vs fp64 reference
uv run python tests/test_qmv.py --kernel v2_orig --bits 3
uv run python tests/test_qmv.py --kernel v2_orig --bits 4

# 4. Fast end-to-end quantization + C4 PPL smoke test (OPT-125M, tiny sample count)
uv run python src/gptq_quantize.py --models 125m --bits 4 --groupsize 128 \
  --method cuda_v1 --nsamples-train 8 --nsamples-eval 4 --eval --profile \
  --output-dir /tmp/$USER/mygptq_smoke \
  --timing-csv /tmp/$USER/smoke_timing.csv \
  --out /tmp/$USER/smoke_ppl.csv
```

> **Note on `test_quant_cuda.py` on RTX 2000 Ada (`sm_89`):** `test_unpack_4bit`, `test_dequant_4bit_half`, and `test_gptq_quant_4bit_{v0,v1}` pass cleanly. On `1024x4096 g128 sym`, cuBLAS summation-order rounding on `sm_89` vs `sm_120` can flip 1 group out of ~32,500 on a `-7.5` rounding tie (`zeros match 1.00000`, identical objective), tripping the strict `assert zero_match == 1.0` check; this does not affect quantization accuracy (C4 PPL matches within `±0.02`).

---

## 3. Reproducing Quantization & Perplexity Results

All commands run from the repo root.
> **Important rules for CUDA quantization (`--method cuda_v0` / `cuda_v1`):**
> - **Always pass `--bits 4`** (default is `--bits 4 3`; CUDA quantization kernels are 4-bit only).
> - Supported group sizes for CUDA quantization are **`--groupsize 128`** and **`--groupsize -1`** (per-row).
> - Do not pass `--act-order` when comparing PyTorch vs CUDA (`--act-order` is implemented on `--method torch` only).

### A. OPT-125M through OPT-6.7B (4-bit, `groupsize=128`)
Fits comfortably in 16 GB VRAM without activation offloading or sequential evaluation:

```bash
export HF_HOME=/tmp/$USER/hf_cache

for m in torch cuda_v0 cuda_v1; do
  uv run python src/gptq_quantize.py \
    --models 125m 350m 1.3b 2.7b 6.7b \
    --bits 4 --groupsize 128 --method $m --eval --profile \
    --output-dir /tmp/$USER/mygptq_out \
    --timing-csv results/quant_timing_repro.csv \
    --out results/quant_c4_ppl_repro.csv
done
```

### B. OPT-13B (4-bit, `groupsize=128`, 16 GB VRAM)
Pass `--offload-acts` to keep the 5 GiB calibration activation buffers in CPU RAM (whole-GPU eval still fits in 16 GB VRAM on an idle GPU):

```bash
for m in torch cuda_v0 cuda_v1; do
  uv run python src/gptq_quantize.py \
    --models 13b --bits 4 --groupsize 128 \
    --method $m --offload-acts --eval --profile \
    --output-dir /tmp/$USER/mygptq_out \
    --timing-csv results/quant_timing_repro.csv \
    --out results/quant_c4_ppl_repro.csv
done
```

### C. OPT-30B (4-bit, `groupsize=128`, 16 GB VRAM + 31 GiB CPU RAM)
Run quantization and sequential evaluation as **two separate commands** so Linux reclaims allocator memory before evaluation (our `meta` + `mmap` checkpoint loader in `src/quant_common.py` avoids allocating the 60 GiB FP16 skeleton):

```bash
# Step 1: Quantize OPT-30B (~37 min on RTX 2000 Ada, ~8.3 GiB VRAM, ~27.1 GiB CPU RAM)
uv run python src/gptq_quantize.py \
  --models 30b --bits 4 --groupsize 128 \
  --method cuda_v1 --offload-acts --profile \
  --output-dir /tmp/$USER/mygptq_out \
  --timing-csv results/quant_timing_repro.csv

# Step 2: Evaluate C4 validation PPL block-by-block (~18 min, 256 windows)
uv run python src/evaluate.py \
  /tmp/$USER/mygptq_out/opt-30b_gptq_cuda_v1_w4_g128 \
  --sequential --no-train \
  --out results/quant_c4_ppl_repro.csv
```

### D. Comparing `dequant_4bit_half` CUDA Eval vs. PyTorch Unpack Eval
`QuantizedLinearLayerPacked4.forward` uses the custom `quant_cuda.dequant_4bit_half` kernel by default (~2.3× faster eval, identical PPL). Compare against the PyTorch unpack fallback with `--no-dequant-kernel`:

```bash
CKPT=/tmp/$USER/mygptq_out/opt-6.7b_gptq_cuda_v1_w4_g128
uv run python src/evaluate.py "$CKPT" --no-train
uv run python src/evaluate.py "$CKPT" --no-train --no-dequant-kernel
```

### E. Non-GPTQ Baselines (RTN and FP16)
```bash
# Round-to-nearest baseline (per-row only)
uv run python src/rtn_quantize.py --models 125m 350m 1.3b 2.7b --bits 4 --eval

# Unquantized FP16 baseline (appends to results/c4_ppl.csv)
uv run python src/run_c4_ppl.py --models 125m 350m 1.3b 2.7b
```

### Where Quantization Outputs Are Saved
- **`--timing-csv`** (default `results/quant_timing.csv`): Wall-clock `quantization_seconds`, peak/average VRAM and CPU RSS/VMS, per-stage GPU profile totals (`profile_*_gpu_ms`), and `train_ppl` / `val_ppl`.
- **`--out`** (default `results/quant_c4_ppl.csv`): Per-split C4 perplexity (`train` and `val`) and eval time.
- **`<output-dir>/<model>_<method>_w<bits>_g<groupsize>/`**: `model.pt`, `info.json`, and `profile.json` (open in [https://ui.perfetto.dev](https://ui.perfetto.dev)).

---

## 4. Reproducing 3-Bit & 4-Bit Inference Results

### A. Isolated 3-Bit Kernel Latency & Memory Bandwidth
Measures median latency (µs) and achieved bandwidth (GB/s and % of GPU peak) across OPT-6.7B linear shapes (`4096→4096`, `4096→12288`, `4096→16384`, `16384→4096`):

```bash
for K in orig v0 v1 v2 v2_orig; do
  uv run python bench/bench_kernel.py --kernel $K
done
```

### B. End-to-End Batch-1 Decoding (OPT-6.7B, OPT-13B, OPT-30B)
The QMV inference kernels (`csrc/qmv_kernel.cu`, `csrc/qmv4_kernel.cu`) use per-row scales/zeros, so they require **`--groupsize -1`** checkpoints.

**Step 1: Generate per-row (`--groupsize -1`) checkpoints**
```bash
export HF_HOME=/tmp/$USER/hf_cache

# 4-bit (g-1) checkpoints via cuda_v1
uv run python src/gptq_quantize.py \
  --models 6.7b 13b 30b --bits 4 --groupsize -1 \
  --method cuda_v1 --offload-acts \
  --output-dir /tmp/$USER/mygptq_out \
  --timing-csv results/quant_timing_g-1_repro.csv

# 3-bit (g-1) checkpoints via torch (CUDA quant kernels are 4-bit only)
uv run python src/gptq_quantize.py \
  --models 6.7b 13b 30b --bits 3 --groupsize -1 \
  --method torch --offload-acts \
  --output-dir /tmp/$USER/mygptq_out \
  --timing-csv results/quant_timing_g-1_repro.csv
```

**Step 2: Run all 8 decoding configurations (5 × 3-bit + 3 × 4-bit)**
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` avoids allocator fragmentation so even **4-bit `OPT-30B`** fits in 16 GB VRAM:

```bash
export HF_HOME=/tmp/$USER/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for S in 6.7b 13b 30b; do
  M="facebook/opt-$S"
  CK3="/tmp/$USER/mygptq_out/opt-${S}_gptq_torch_w3_g-1"
  CK4="/tmp/$USER/mygptq_out/opt-${S}_gptq_cuda_v1_w4_g-1"
  {
    for L in orig adjLinearV1 adjLinear adjLinearV2Orig; do
      echo "=== $S 3-bit HF + $L ==="
      uv run python -u bench/bench_model.py \
        --bits 3 --model "$M" --ckpt "$CK3" --layer "$L"
    done
    echo "=== $S 3-bit Our Engine ==="
    uv run python -u bench/engine.py \
      --bits 3 --model "$M" --ckpt "$CK3"

    for L in adjLinear4 adjLinearV2Orig4; do
      echo "=== $S 4-bit HF + $L ==="
      uv run python -u bench/bench_model.py \
        --bits 4 --model "$M" --ckpt "$CK4" --layer "$L"
    done
    echo "=== $S 4-bit Our Engine ==="
    uv run python -u bench/engine.py \
      --bits 4 --model "$M" --ckpt "$CK4"
  } 2>&1 | tee "results/inference_opt-${S}_repro.log"
done
```

Each `bench/engine.py` run also verifies correctness against Hugging Face (`top-1 agree N/128, ppl HF ..., mine ...`).

---

## 5. Reference CSIL Results Included in This Repository

All recorded CSIL outputs (`NVIDIA RTX 2000 Ada Generation`, 16 GB VRAM) are checked into `results/`:
- Quantization (`g128`, `125M` → `30B`): [results/quantization_log/quant_timing_final.csv](results/quantization_log/quant_timing_final.csv), [results/quantization_log/quant_c4_ppl_final.csv](results/quantization_log/quant_c4_ppl_final.csv)
- Quantization (`g-1`, `6.7B` → `30B`, 3-bit & 4-bit): [results/quantization_log/quant_timing_g-1.csv](results/quantization_log/quant_timing_g-1.csv)
- Unmodified Official GPTQ Repo Baseline (`g128`, `125M` → `6.7B`): [results/quantization_log/original_gptq_performance.csv](results/quantization_log/original_gptq_performance.csv)
- Batch-1 Decoding (`6.7B`, `13B`, `30B`): [results/decode_log/inference_opt-6.7b.log](results/decode_log/inference_opt-6.7b.log), [results/decode_log/inference_opt-13b.log](results/decode_log/inference_opt-13b.log), [results/decode_log/inference_opt-30b.log](results/decode_log/inference_opt-30b.log)

### Headline Quantization Results (CSIL RTX 2000 Ada, 4-bit `g128`)

| Model | Orig GPTQ | Our Torch | CUDA v0 | **CUDA v1** | Kernel (`Torch → v1`) | Peak VRAM (`v1`) | C4 Val PPL (`v1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `OPT-125M` | `50.4 s` | `12.0 s` | `7.2 s` | **`7.1 s`** | `5.60 → 0.29 s` (`19.1×`) | `0.80 GiB` | `27.91` |
| `OPT-350M` | `142.0 s` | `35.5 s` | `23.3 s` | **`23.0 s`** | `14.38 → 1.06 s` (`13.6×`) | `1.07 GiB` | `24.03` |
| `OPT-1.3B` | `399.8 s` | `106.4 s` | `88.8 s` | **`83.4 s`** | `29.25 → 4.87 s` (`6.0×`) | `2.20 GiB` | `16.41` |
| `OPT-2.7B` | `723.5 s` | `210.0 s` | `189.4 s` | **`175.5 s`** | `48.36 → 10.92 s` (`4.4×`) | `2.78 GiB` | `14.59` |
| `OPT-6.7B` | `1,567.7 s` | `500.9 s` | `520.0 s` | **`451.8 s`** | `82.54 → 35.04 s` (`2.4×`) | `4.70 GiB` | `12.86` |
| `OPT-13B`* | — | `1,011.3 s` | `1,123.4 s` | **`945.5 s`** | `146.9 → 78.3 s` (`1.9×`) | `4.22 GiB` | `12.14` |
| `OPT-30B`* | — | — | — | **`2,245.0 s`** | `v1: 233.6 s` | `8.25 GiB` | `11.50` |

*\*`OPT-13B` and `OPT-30B` ran with `--offload-acts`.*

### Headline Batch-1 Decoding Results (CSIL RTX 2000 Ada, `ms/token`, `groupsize=-1`)

| Bits | Method | OPT-6.7B | OPT-13B | OPT-30B |
| :---: | :--- | :---: | :---: | :---: |
| 3 | HF + Original | `16.16` | `28.72` | `61.38` |
| 3 | HF + V2 | `16.18` | `29.14` | `63.87` |
| 3 | HF + V2-orig | `15.77` | `28.54` | `61.11` |
| 3 | **Our engine (V2-orig)** | **`15.35`** | **`27.95`** | **`60.22`** |
| 4 | HF + V2 | `19.81` | **`36.57`** | `79.05` |
| 4 | HF + V2-orig | `19.69` | `37.22` | `79.63` |
| 4 | **Our engine (V2-orig)** | **`19.22`** | `36.63` | **`78.58`** |

---

## 6. Notes & Troubleshooting

- **Offline reruns after caching:** Once models and C4 shards are downloaded into `$HF_HOME`, set `export HF_HUB_OFFLINE=1` to skip Hub network checks and avoid background download threads during timing.
- **Re-running on non-CSIL machines with older drivers:** `pyproject.toml` pins `torch==2.14.1+cu132` for CSIL's driver `595.x` / CUDA `13.2+`. On older drivers (e.g., driver `580` / CUDA `13.0`), switch `cu132` → `cu130` in [pyproject.toml](pyproject.toml) and run `uv sync --managed-python`.
- **Thermal note on CSIL:** The compact 70W blower-style RTX 2000 Ada can reach ~85–87°C under sustained multi-minute runs (`OPT-13B` / `30B`), where minor thermal clock throttling can cause small run-to-run timing variance.
- **Adding a new inference kernel:** Implement the kernel and launcher in `csrc/qmv_kernel.cu` (or `csrc/qmv4_kernel.cu`), bind it in [csrc/quant_cuda.cpp](csrc/quant_cuda.cpp), rebuild with `uv run python setup_cuda.py build_ext --inplace`, and register it in `KERNELS` in [tests/test_qmv.py](tests/test_qmv.py) and [bench/bench_kernel.py](bench/bench_kernel.py) (and optionally subclass `OrigQ3Linear` / `MyQ4Linear` in [bench/bench_model.py](bench/bench_model.py)).
