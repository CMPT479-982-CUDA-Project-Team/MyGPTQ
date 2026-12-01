# MyGPTQ: Project State, History, and Lab Workstation Guide

This file is for teammates and for their coding agents. It covers:
- what the repository does today,
- how we got here,
- how to run it on the school lab workstation (CSIL),
- which settings are and aren't supported.

State as of 2026-12-01 (HEAD `e6034d4`, branch `main`).

> **Agents reading this file: the rules that matter most**
> 1. The CUDA kernels (`--method cuda_v0` / `cuda_v1`) only support **4-bit** weights, with either **`--groupsize 128`**
>    or **`--groupsize -1`** (one grid per row). Any other group size fails with an assertion.
> 2. **Always pass `--bits 4` with a CUDA method.** The default is `--bits 4 3`. A 3-bit run on the CUDA path does
>    **not** raise an error, but its results are wrong (see [Limitations](#limitations-and-constraints)).
> 3. **`--act-order` is ignored on the CUDA path.** The run still records `act_order=True` and adds `_act` to the
>    folder name. Don't use `--act-order` for torch-vs-CUDA comparisons.
> 4. **When comparing the PyTorch and CUDA versions, use identical settings.** That means the same `--groupsize`
>    (use `128` as the standard comparison setting), `--bits 4`, `--sym` or not, `--nsamples-train`, `--seed`, and
>    the same GPU. The default `--groupsize` is `-1`, so pass `--groupsize 128` explicitly on **both** runs.
> 5. Build the extension on the machine that runs it (`python setup_cuda.py build_ext --inplace`), even for
>    `--method torch`. `src/gptq_quantize.py` imports `quant_cuda` at module level.
> 6. Run everything from the repository root with `.venv` active.

---

## 1. What the project is

This is a course project for GPU Architecture and Programming. We quantize OPT language models (125M to 6.7B and
larger) to 4-bit weights with **GPTQ** (Frantar et al., 2022), using two implementations:

- a **PyTorch reference implementation** of the GPTQ algorithm (`src/gptq_core.py`, ported from Ahmed's code);
- **custom CUDA kernels** that run the GPTQ column loop (quantize a column → compensate the error in the rest of the
  128-column batch → lazy update of the remaining columns) on the GPU in a single kernel launch per layer
  (`csrc/quant_cuda_kernel.cu`).

The goal is to make quantization faster with the CUDA kernels while keeping the same accuracy. We measure accuracy as
C4 perplexity and compare it with the PyTorch reference and the FP16 and RTN (round-to-nearest) baselines.

## 2. Repository layout

| Path | What it is |
|---|---|
| `src/gptq_quantize.py` | **Main GPTQ entry point.** `--method torch \| cuda_v0 \| cuda_v1`. Defines `GPTQLayerQuantizer` (torch) and `GPTQLayerQuantizerCUDA_V0/_V1` (CUDA). |
| `src/rtn_quantize.py` | RTN baseline entry point (per-row only). |
| `src/evaluate.py` | Loads saved runs from `output/<run>/` and measures C4 train/val perplexity. |
| `src/run_c4_ppl.py` | FP16 perplexity baselines for unquantized models (Ahmed's script) → `results/c4_ppl.csv`. |
| `src/gptq_core.py` | Ahmed's PyTorch GPTQ (`Quantizer`, `GPTQ.add_batch`, `GPTQ.quantize`). Our edits are marked `# MyGPTQ`. |
| `src/quant_common.py` | Framework: `QuantConfig`, `QuantizedWeight`, 4-bit packing, `QuantizedLinearLayerPacked4`, the block-by-block `quantize_model` driver, save/load. |
| `src/run_utils.py` | Shared CLI options (`add_common_cli_args`), the model × bits sweep (`run_quantization`), CSV writing. |
| `src/data_c4.py`, `src/eval_ppl.py` | Ahmed's C4 loading and perplexity code (whole-model and block-by-block "sequential" evaluation). |
| `src/opt_model_utils.py` | OPT loading and `OPTModelAdapter`, which lists the blocks and linear sublayers of an OPT model. |
| `src/profiler.py` | `Profiler` with CPU and CUDA-event timing, NVTX ranges, and Chrome-trace JSON output (`--profile`). |
| `src/datautils.py` | Older data utilities from the initial scaffold. The current pipeline uses `data_c4.py`. |
| `csrc/quant_cuda.cpp` | pybind11 bindings and host wrappers (input checks, allocation of output tensors). |
| `csrc/quant_cuda_kernel.cu` | Kernels: `unpack_4bit`, GPTQ **v0** and **v1** (each templated on `enable_groups`). |
| `csrc/quant_cuda_kernel_claude.cu.txt` | Untracked reference kernel written by Claude earlier. It isn't built (`.txt`). We used it only to compare ideas when optimizing v1. |
| `setup_cuda.py` | Builds every `csrc/*.cpp` / `*.cu` into the `quant_cuda` extension inside `src/`. |
| `tests/test_quant_cuda.py` | Checks the kernels against the PyTorch reference (plain script, not pytest). |
| `docs/environment.md` | Environment decisions (uv, pinned versions, CUDA 13.0 matching). |
| `docs/todo_list.md` | Open TODOs. |
| `docs/Progress_Report.pdf` | Course proposal and progress report. |
| `output/` (git-ignored) | One folder per quantization run: `model.pt`, `info.json`, and optionally `profile.json`. |
| `cache/` (git-ignored) | Tokenized C4 tensors, e.g. `c4_train_opt_seq2048_n128_seed0.pt`, `c4_val_opt_seq2048.pt`. |
| `results/` | CSVs that runs append to (`quant_c4_ppl.csv`, `c4_ppl.csv`). |

Comments that start with `# YHB:` are notes by the user (Hebin). `# ate2` comments and the files marked "Ported from
Ahmed's code" come from Ahmed. We kept his code as intact as possible on purpose.

## 3. How the pipeline works

`run_quantization` (in `run_utils.py`) runs the following for each `(model, bits)` pair:

1. **Load the C4 data once.** The calibration/train set is `--nsamples-train` (default 128) random 2048-token windows
   from C4 train shard 0, using `--seed`. The validation set is the first 1100 docs of C4 validation shard 0, cut
   into `--nsamples-eval` (default 256, max 256) windows. Tokenized tensors are cached in `cache/`.
2. **`quantize_model`** (in `quant_common.py`) goes through the model one transformer block at a time:
   - `capture_inputs`: a Catcher module records the inputs to block 0.
   - For each block: move the block to the GPU. Register forward hooks that call `add_batch` (Hessian accumulation
     `H = 2/n Σ XXᵀ`, done with one fp16→fp32 `torch.addmm`). Run all calibration samples through the block
     (`calib_forward`). Quantize each linear sublayer (`quantize/<name>`). Then run the block again with the
     quantized weights (`requant_forward`), which produces the inputs for the next block.
3. **Per-layer quantization**:
   - torch: `GPTQ.quantize`. Steps: dead-column fix → optional act-order permutation → dampening (`--percdamp`,
     default 0.01) → Cholesky of H⁻¹ (`cholesky_inv`) → Python loop over columns in 128-column batches
     (`gptq_loop`).
   - CUDA: the same `hessian_prep` and `cholesky_inv` in PyTorch, then **one kernel launch** (`kernel`) that
     returns uint8 codes and, with groups, `[rows, n_groups]` scales and zeros.
4. **Pack and save**: weights are packed as 4-bit (two codes per byte) into `QuantizedLinearLayerPacked4` and saved to
   `output/<model>_<method>_w<bits>_g<groupsize>[_sym][_act]/model.pt`, together with `info.json`.
5. **With `--eval`**: measure train and val perplexity, append rows to `results/quant_c4_ppl.csv`, and print a
   summary.

The forward pass of the quantized model **dequantizes in PyTorch**: `QuantizedLinearLayerPacked4.forward` unpacks,
dequantizes, then calls `F.linear`. No fused dequantize+matmul kernel exists yet. Evaluating a quantized model is
therefore not faster than FP16 and isn't meant to be. Our speed work covers the **quantization** time only.

## 4. The CUDA kernels

Both GPTQ kernels compute the same thing as `gptq_core.GPTQ.quantize` with `blocksize=128`, no act-order, 4-bit.
The lazy batch size is fixed at compile time (`GPTQ_LAZY_BATCH_SIZE = 128`). With groups enabled, **a group is
exactly one lazy batch**, which is why only `groupsize=128` works. The kernel fits each group's grid at the start of
its batch, on the error-compensated weights, the same way the reference does.

Python bindings (`quant_cuda.*`):
- `gptq_quant_4bit_v0(W, scale, zero, Hinv)` / `gptq_quant_4bit_v1(...)` → codes. Without groups, the per-row grid
  comes from `Quantizer.find_params` in Python. `--sym` works by passing a symmetric grid.
- `gptq_quant_4bit_v0_groups(W, Hinv, sym=False)` / `..._v1_groups` → `(codes, scales, zeros)` for groupsize 128.
  The kernel itself handles symmetric mode (zero point fixed at 8).
- `unpack_4bit(packed)`: a toolchain smoke test, and a starting point for a future dequantize kernel.

**v0** (the working CUDA baseline):
- One block of 128 threads per weight row.
- Step 0 (groups only) fits the grid with a warp-shuffle block min/max reduction.
- Step 1: thread 0 quantizes the column.
- Step 2: the 128 threads compensate the rest of the batch.
- Step 3: lazy update of the columns to the right. It reads weights, errors (a global buffer) and `h_inv` from
  global memory.

**v1** (the current best):
- 2D blocks of 128 × 8 threads (8 rows per block, 1024 threads, `__launch_bounds__(1024)` to stay at 64 registers).
- The batch weights, errors, scales/zeros and the upper triangle of the 128×128 `h_inv` block are kept in **shared
  memory**: about 42 KB static, which fits the 48 KB static limit.
- Step 3 uses **register tiling**. Each thread owns one column, keeps 8 per-row accumulators, and loads each `h_inv`
  value once for all 8 rows.
- Its output codes are bit-identical to v0.
- `csrc/quant_cuda_kernel.cu` still contains a commented-out "all threads in Step 2" variant. It was slower, and we
  left it there for reference.

### Measured performance (RTX 5070 Ti, 16 GB, sm_120, development machine)

The GPTQ column loop alone, per layer, in ms (OPT-6.7B / 13B shapes; no-group and g128 times are the same for v1):

| Shape | PyTorch loop | CUDA v0 | CUDA v0 g128 | **CUDA v1** |
|---|---|---|---|---|
| 4096×4096 | 229 | 46 | 34 | **20** |
| 16384×4096 | 228 | 181 | 129 | **76** |
| 4096×16384 | 922 | 634 | 515 | **209** |
| 5120×5120 | 285* | 98 | 71 | **39** |
| 20480×5120 | 293* | 370 | 266 | **144** |
| 5120×20480 | 1146* | 1305 | 954 | **435** |

\*measured in an earlier session against the first, unoptimized v0. For the whole OPT-6.7B model, the GPTQ loop
takes about 66 s in PyTorch and about 11.7 s with v1 (about 5.7× faster).

End-to-end quantization, 4-bit, 128 calibration samples:

| Model | Setting | Method | Train PPL | Val PPL | Quantize time |
|---|---|---|---|---|---|
| opt-125m | g128 | cuda_v0 / torch | — | 28.00 / 28.00 | 5.6 s / 10.4 s |
| opt-1.3b | g128 | cuda_v1 / torch | 15.73 / 15.73 | 16.41 / 16.43 | 61.8 s / 87.1 s (before the addmm change) |
| opt-1.3b | g128 | cuda_v1 (after the addmm change) | 15.74 | 16.42 | **32.7 s** |
| opt-6.7b | none | cuda_v1 / torch | 12.67 / 12.66 | 13.18 / 13.18 | 336 s / 385 s (before the addmm change) |
| opt-6.7b | g128 | cuda_v1 / torch | 12.38 / 12.38 | 12.85 / 12.85 | 342 s / 386 s (before the addmm change) |

The CUDA and torch versions agree to within about ±0.02 perplexity. The small differences come from fp32
rounding-order differences, which flip a few codes that sit right at a rounding boundary. These are not bugs.

**Where the time goes now** (opt-1.3b, cuda_v1, g128, 32.7 s total):
- forward passes (`calib_forward` + `requant_forward`): about 15.7 s; already at the GPU's compute limit;
- `add_batch` (Hessian): 11.2 s;
- `cholesky_inv`: 2.8 s;
- `kernel`: 1.4 s;
- other: about 1.6 s.

The GPTQ kernel is no longer the bottleneck at the whole-model level. To show the kernel speedup itself, compare the
`gptq_loop` (torch) event with the `kernel` (CUDA) event from `--profile`.

## 5. Major steps so far (from the commit history and our working sessions)

1. **2026-11-13 to 11-16: scaffold.** A general quantization framework (`QuantConfig`, `LayerQuantizer`/`QuantMethod`
   protocols, block-by-block driver, OPT adapter) and an RTN baseline (`d1baadf`).
2. **11-22 to 11-23: evaluation and save/load.** Evaluation functions, save and load of quantized models, and a fix to
   `capture_block_inputs` (`879b2a6`, `5147433`). We reviewed the design against the progress report and the official
   GPTQ code. We dropped the 6-bit and 8-bit plans and kept 4-bit (2–4-bit values are stored in 4-bit packing).
3. **11-25: integrated Ahmed's work** (`fbb91ca` … `10c49d7`). His C4 data and eval code became the standard eval
   set (first 1100 C4 validation docs) with his train-PPL metric. We plugged his GPTQ into the `GPTQLayerQuantizer`
   stub and adopted his CLI options and CSV format. We added activation offloading (`--offload-acts`) and
   block-by-block evaluation (`--sequential-eval`) from his `run_gptq_c4_big.py`.
4. **11-25: CUDA build setup** (`51edb41`). Added `setup_cuda.py`, the bindings, the `unpack_4bit` smoke-test kernel
   and the tests. Pinned torch `cu130` to match the system `nvcc` 13.0.
5. **11-25: GPTQ CUDA kernel v0** (`7536a01`, `3908873`, `bb0e9b6`, `3e3e17c`). The user's single-kernel design
   (Steps 1–3 in one launch). We fixed it with minimal changes in the user's own style, then integrated it as
   `--method cuda_v0`. It matched torch perplexity. At first it was slower than the PyTorch loop on large layers.
6. **11-29: groupsize 128 in v0** (`8738c41`). Template `<enable_groups>`, in-kernel grid fitting with a
   `__shfl_down_sync` min/max reduction, `[rows, n_groups]` scale/zero outputs, and an `assert groupsize == 128`
   in Python. The CSV labels get a `_NO_GROUP` / `_G128` suffix.
7. **11-29: symmetric quantization in v0** (`6b7bf3f`). A runtime `symmetric` flag. The scale is computed as
   `x * (1/15)` to match PyTorch bit for bit.
8. **11-29: kernel v1** (`e397407`, `d3d9ac1`, `fd41ffc`, `4abee2b`). 2D blocks, then shared memory (the global
   `err` buffer was removed), then 8-row register tiling in Step 3. Added `--method cuda_v1`. Tested on OPT-6.7B
   end to end.
9. **11-29 to 11-30: profiler** (`da680a5`, `381a6bf`). `--profile` prints a per-stage summary and writes a
   Perfetto-viewable `profile.json`. We fixed the CPU/GPU track alignment and the trace import errors.
10. **11-30: README usage examples** (`02e0ce2`).
11. **11-30: faster Hessian accumulation** (`f0963cc`). `GPTQ.add_batch` now uses a single fp16-input / fp32-output
    `torch.addmm`. `add_batch` went from 40.1 s to 11.2 s, and opt-1.3b quantization from 61.8 s to 32.7 s.
12. **11-30: batching in `run_block`: evaluated and rejected.** A single 2048-token sample already saturates the GPU
    (batch 32 was only 2% faster), so we made no code change.

## 6. Running on the lab workstation

### 6.1 One-time setup

```bash
# 1. uv (installs to ~/.local/bin, no root needed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. venv with pinned packages (torch 2.14.1+cu130, transformers 5.20.2, ...)
uv venv --python 3.12 --managed-python .venv
uv pip install --python .venv -r requirements.txt --index-strategy unsafe-best-match

# 3. build the CUDA extension ON THIS MACHINE, then run the kernel tests
source .venv/bin/activate
nvidia-smi --query-gpu=name,compute_cap --format=csv      # note the compute capability, e.g. 8.6
TORCH_CUDA_ARCH_LIST="8.6" python setup_cuda.py build_ext --inplace   # use the value printed above
python tests/test_quant_cuda.py                            # must print OK for unpack, v0, v1 (+ groups)
```

Before step 2, check these on the lab machine:
- **CUDA toolkit and driver versions.** Run `nvcc --version` and check `nvidia-smi` (the "CUDA Version" field). The
  torch wheel is `cu130`, and PyTorch's extension builder needs the `nvcc` major.minor version to **match** the CUDA
  version torch was built with. The driver must also support CUDA 13.0 (driver 580 or newer).
  - If the lab has a different toolkit, for example CUDA 12.x, change the `--extra-index-url` and the `torch==…+cuXXX`
    tag in `requirements.txt` to the matching wheel. Don't try to force a mismatched build.
  - If `nvcc` isn't on `PATH`, look for a module or a `/usr/local/cuda-*/bin` directory.
- **The `torch.addmm(..., out_dtype=torch.float32)` call in `gptq_core.add_batch`** needs a recent torch (the pinned
  2.14.1 has it). If you downgrade torch and it fails, revert to the original fp32 code, which is kept in a comment
  right above it.
- **Rebuild after any change in `csrc/` and on every new machine.** Remove `build/` and
  `src/quant_cuda*.so` if you switch GPUs or toolkits. A stale `.so` from another machine either fails to load or
  silently runs old code.
- **The kernel's resource needs** are 1024-thread blocks, 64 registers per thread, and about 42 KB of static shared
  memory. Any GPU from Volta (sm_70) onward can run it. If a launch fails with "too many resources requested", report
  it. Don't change block sizes yourself.

### 6.2 Disk, cache, and network

- The first run downloads OPT weights and C4 shard 0 (train and validation) from the Hugging Face Hub. You need
  network access, or a pre-filled cache.
- **The home-directory quota is a real risk.** On the dev machine, `.venv` took 5.7 GB, the uv cache 5.6 GB, and the
  HF cache about 20 GB after OPT-6.7B. Point the caches at a scratch disk:
  ```bash
  export MYGPTQ_CACHE_ROOT=/path/to/scratch/mygptq   # HF models/datasets -> $ROOT/hf_cache, tokenized C4 -> $ROOT/cache
  export UV_CACHE_DIR=/path/to/scratch/uv-cache
  ```
  Without `MYGPTQ_CACHE_ROOT`, models and datasets go to the default HF cache (`~/.cache/huggingface`, or `HF_HOME`)
  and tokenized tensors go to `./cache`. `evaluate.py` and the quantize scripts must use the **same** cache root, or
  they will download and tokenize again.
- Each saved run in `output/` holds a full model checkpoint. Delete runs you no longer need.

### 6.3 GPU memory

- The dev GPU has 16 GB, and OPT-6.7B ran end to end there. On a smaller GPU, or for 13B and larger:
  - `--offload-acts`: keeps the calibration activations on the CPU (saves 2 × nsamples × 2048 × hidden × 2 bytes of
    VRAM, at the cost of host↔device copies).
  - `--sequential-eval` (`gptq_quantize.py` / `rtn_quantize.py`) or `--sequential` (`evaluate.py`): evaluates block
    by block, so the whole model never sits on the GPU.
- These options change timing. Use the same memory options on both sides of a comparison.
- If another user is on the GPU (shared lab machines), timings are unreliable. Check `nvidia-smi` first.

### 6.4 Typical commands

```bash
source .venv/bin/activate

# smoke test (fast): tiny calibration and eval sets
python src/gptq_quantize.py --models 125m --bits 4 --groupsize 128 --method cuda_v1 \
    --nsamples-train 8 --nsamples-eval 4 --eval

# fair torch-vs-CUDA comparison: identical settings except --method
for m in torch cuda_v1; do
  python src/gptq_quantize.py --models 1.3b --bits 4 --groupsize 128 --method $m --eval --profile
done

# per-row (no groups) comparison, also valid for CUDA
python src/gptq_quantize.py --models 1.3b --bits 4 --groupsize -1 --method cuda_v1 --eval

# baselines
python src/rtn_quantize.py --models 1.3b --bits 4 --eval    # RTN, per-row only
python src/run_c4_ppl.py --models 1.3b                       # FP16

# re-evaluate saved runs
python src/evaluate.py output/opt-1.3b_gptq_cuda_v1_w4_g128 output/opt-1.3b_gptq_torch_w4_g128
```

Where the results go:
- **CSV**: rows are appended to `results/quant_c4_ppl.csv` (`--out` changes this). The `method` column reads e.g.
  `GPTQ_CUDA_V1_G128` or `GPTQ_TORCH_NO_GROUP`. Rows written by `evaluate.py` use the plain method name from
  `info.json`, e.g. `GPTQ_CUDA_V1`, so check the `groupsize` column too.
- **Columns**: `quant_seconds` is wall-clock time for `quantize_model` only, without data loading, packing or eval.
  `eval_seconds` is per split.
- **Run folder**: `output/<model>_gptq_<method>_w4_g<groupsize>/`. A rerun with the same settings **overwrites** it.
- **Profiles**: with `--profile`, `profile.json` goes into the run folder (open it at https://ui.perfetto.dev).
  The printed summary has GPU totals per stage: `calib_forward`, `add_batch`, `hessian_prep`, `cholesky_inv`,
  `gptq_loop` (torch) or `kernel` (CUDA), and `requant_forward`.

## 7. Limitations and constraints

**CUDA path (`--method cuda_v0` / `cuda_v1`):**
- **4-bit only.** `MAXQ_4BIT = 15` is hard-coded in the kernel, and nothing in Python checks `--bits`.
  - With `--bits 3` and no groups, Python fits a 3-bit grid (maxq = 7) but the kernel clamps codes to 0..15, so the
    results are wrong.
  - With `--bits 3 --groupsize 128`, the kernel quantizes at 4 bits, but the run is labelled 3-bit.
  - The default `--bits` is `4 3`, so **always pass `--bits 4`**.
- **Group size: only `128` or `-1`.** Other values stop with
  `AssertionError: CUDA v1 kernel only supports --groupsize 128`.
- **No act-order.** `--act-order` is silently ignored, but `info.json` and the folder name (`_act`) say it was on.
- **`--blocksize` is ignored.** The lazy batch size is fixed at 128 in the kernel. `--percdamp` is honored.
- `--sym` works with and without groups.
- **Inputs must be fp32, contiguous, and on CUDA.** The Python wrapper handles this (`W.float()`, `.contiguous()`).
- **Expect small differences from torch.** About 0.01–0.03% of codes differ, and perplexity differs by about ±0.02.
  This is expected. The tests allow up to 0.1% code mismatches and a 1e-3 relative difference in the objective.

**PyTorch path (`--method torch`):**
- Supports any `--groupsize`, `--act-order`, `--sym`, and 2–4 bits.
- 3-bit is stored in 4-bit packing ("TODO: fully support 3-bit"). It has had far less testing than 4-bit.

**For comparisons between torch and CUDA:**
- Use the same `--bits 4`, the same `--groupsize` (128 is our standard; -1 is also valid), the same `--sym`,
  `--nsamples-train`, `--seed`, `--percdamp`, memory options (`--offload-acts`), and the same GPU, with no other jobs
  on it.
- Don't use `--act-order` on either side.
- Report both the end-to-end `quant_seconds` and the profiled `gptq_loop` vs `kernel` times. End to end, the forward
  passes and the Hessian dominate, so the end-to-end speedup is much smaller than the kernel speedup.
- The first model run in a process includes CUDA and cuBLAS warm-up. For timing, either sweep several models in one
  command or repeat a run and use the second result.

**Models and data:**
- Only OPT models work (`OPTModelAdapter`, and `model.decoder.layers.{i}` is hard-coded in `quantize_model`). Pass
  `--models` as `125m`, `350m`, `1.3b`, `2.7b`, `6.7b`, `13b`, ... or a full HF id.
- `seqlen` is 2048. At most 256 validation windows.

**Tools:**
- Nsight Compute may fail with `ERR_NVGPUCTRPERM` on machines where GPU performance counters are limited to admins.
  This is likely on lab machines, and it was the case on the dev box. Nsight Systems
  (`nsys profile -t cuda,nvtx python ...`) and our `--profile` still work, because the profiler emits NVTX ranges.

**Repo state:**
- `csrc/quant_cuda_kernel_claude.cu.txt`, `docs/Progress_Report.pdf` and `results/` are untracked in git.
- `output/`, `cache/` and `tmp/` are git-ignored.

## 8. Open items and ideas (not done)

- **A fused unpack → dequantize → matmul kernel** for `QuantizedLinearLayerPacked4.forward`. Inference currently
  dequantizes in PyTorch (`docs/todo_list.md`).
- **Use the symmetry of H** in `add_batch`: compute only one triangle. Estimated saving is about 17% of opt-1.3b
  quantization time, and it needs a custom tensor-core kernel.
- **More v1 kernel ideas:**
  - spread the Step 2 work over all threads (one attempt was slower and is commented out in the kernel);
  - skip copying the `h_inv` triangle each batch;
  - a GEMM-style Step 3.
- **Act-order support in the kernel** (permute W and H in Python and pass `g_idx`), plus 3-bit support and an
  explicit `bits == 4` check on the CUDA path.
- q/k/v share the same input, so their three identical Hessians could be computed once.

## 9. Working conventions in this repo

- The user reviews and commits every step themselves, so agents should **not commit**.
- Keep Ahmed's ported code intact. Mark our edits in his files with `# MyGPTQ` and keep the original as a comment.
- The CUDA kernels are the user's own learning work. When fixing them, make minimal changes in the existing style:
  - readable variable names (e.g. `cur_update_col`), no single-letter names;
  - don't rename existing variables;
  - don't add optimizations or extra safety checks unless asked.
- Run `python tests/test_quant_cuda.py` after every kernel change.
