# MyGPTQ Repository Knowledge Index

> **Repository:** `CMPT479-982-CUDA-Project-Team/MyGPTQ`  
> **Scope:** 19 tracked source/doc/config files (~2,433 LOC total)  
> **Purpose:** Post-training weight quantization (**GPTQ** & **RTN**) for Hugging Face **OPT** causal language models with custom **CUDA** quantization kernels (`quant_cuda`), 4-bit weight packing, checkpoint serialization, and C4 perplexity benchmarking.

---

## 1. Architecture & End-to-End Data Flow

```mermaid
flowchart TD
    subgraph CLI["CLI Entry Points (src/)"]
        GPTQ_CLI["gptq_quantize.py<br/>(--method torch | cuda_v0 | cuda_v1)"]
        RTN_CLI["rtn_quantize.py"]
        EVAL_CLI["evaluate.py"]
        FP16_CLI["run_c4_ppl.py"]
    end

    subgraph Orchestration["Shared Pipeline & Data"]
        RUN["run_utils.py<br/>run_quantization() / eval_rows()"]
        DATA["data_c4.py<br/>C4 shards + cached .pt tokens"]
        OPT["opt_model_utils.py<br/>get_opt() / OPTModelAdapter"]
        PPL["eval_ppl.py<br/>evaluate_ppl() / evaluate_ppl_sequential()"]
    end

    subgraph Core["Quantization Core"]
        COMMON["quant_common.py<br/>quantize_model() / QuantizedWeight<br/>pack_4bit / QuantizedLinearLayerPacked4"]
        PYTORCH["gptq_core.py<br/>GPTQ (Hessian + Cholesky + PyTorch loop)<br/>Quantizer (min-max grid)"]
    end

    subgraph CUDA["Custom CUDA Extension (csrc/ -> src/quant_cuda*.so)"]
        BIND["quant_cuda.cpp<br/>pybind11 wrappers + checks"]
        KERN["quant_cuda_kernel.cu<br/>unpack_4bit / gptq_quant_4bit v0 & v1"]
    end

    GPTQ_CLI --> RUN
    RTN_CLI --> RUN
    RUN --> DATA
    RUN --> OPT
    RUN --> COMMON
    RUN --> PPL

    COMMON --> PYTORCH
    GPTQ_CLI --> PYTORCH
    GPTQ_CLI --> BIND
    BIND --> KERN

    EVAL_CLI --> COMMON
    EVAL_CLI --> DATA
    EVAL_CLI --> PPL
    FP16_CLI --> DATA
    FP16_CLI --> PPL
```

### Key Pipeline Stages (`quantize_model`)
1. **Calibration Capture ([`capture_block_inputs`](../src/quant_common.py#L183-L231)):** Moves embeddings/`project_in`/`project_out` + `blocks[0]` to GPU, wraps `blocks[0]` in a `Catcher` module that records inputs + kwargs and raises `ValueError` to short-circuit forward execution. Supports `--offload-acts` (`act_device="cpu"`) to save VRAM.
2. **Block-by-Block Quantization ([`quantize_model`](../src/quant_common.py#L241-L309)):**
   - Moves block `i` to GPU and registers forward hooks on all `nn.Linear` sublayers to call `layer_quantizer.add_batch(inp, out)` (accumulates $H = \frac{2}{n}\sum X X^\top$ for GPTQ; no-op for RTN).
   - Quantizes each linear sublayer (`quantize_layer`), writes dequantized weights back into the live `nn.Linear` for downstream activation accuracy, and stores `QuantizedWeight` on CPU under `model.decoder.layers.{i}.{name}`.
   - Reruns block `i` with quantized weights to generate inputs for block `i+1`.
3. **4-Bit Packing & Serialization ([`make_quant4_model_from_quantized_weights`](../src/quant_common.py#L321-L332), [`save_quant_info_to_json`](../src/quant_common.py#L356-L388)):**
   - Replaces every decoder `nn.Linear` with [`QuantizedLinearLayerPacked4`](../src/quant_common.py#L130-L162) (packs two 4-bit codes per `uint8`: high nibble = even column, low nibble = odd column).
   - Saves `output/<run_dir>/model.pt` (`state_dict`) and `output/<run_dir>/info.json` (config, GPU name, timing, SHA-256 of checkpoint).
4. **Perplexity Evaluation ([`evaluate_ppl`](../src/eval_ppl.py#L12-L29), [`evaluate_ppl_sequential`](../src/eval_ppl.py#L37-L106)):**
   - Computes $\exp(\text{mean token NLL})$ in FP32 over non-overlapping `seqlen` windows on C4 train (calibration) and validation splits, appending rows to CSV (`results/quant_c4_ppl.csv`).

---

## 2. File & Symbol Index

### Build, Environment & Documentation
| File | Role & Key Details |
|---|---|
| [README.md](../README.md) | Quickstart: `uv` venv setup, building `quant_cuda`, running tests. |
| [requirements.txt](../requirements.txt) | Pinned dependencies: `torch==2.14.1+cu130`, `transformers==5.20.2`, `datasets==5.1.0`, `accelerate==1.15.0`, `ninja`, `setuptools`. Requires `--index-strategy unsafe-best-match`. |
| [setup_cuda.py](../setup_cuda.py) | Builds all `.cpp`/`.cu` files in `csrc/` into `src/quant_cuda*.so` (`cxx: -O3`, `nvcc: -O3 --use_fast_math -lineinfo`). Honors `TORCH_CUDA_ARCH_LIST`. |
| [docs/environment.md](./environment.md) | Rationale for `uv` + Python 3.12 + `cu130` (driver 580 / `nvcc` 13.0 matching), disk footprint (~5.7 GB `.venv`, ~20 GB HF cache), CSIL `HF_HOME` notes. |
| [docs/todo_list.md](./todo_list.md) | Open CUDA TODO: wire `unpack_4bit` or a fused `[unpack -> dequantize -> matmul]` kernel into `QuantizedLinearLayerPacked4`. |

### Custom CUDA Extension (`csrc/`)
| File | Symbols | Description |
|---|---|---|
| [csrc/quant_cuda.cpp](../csrc/quant_cuda.cpp) | [`unpack_4bit`](../csrc/quant_cuda.cpp#L39-L46), [`gptq_quant_4bit`](../csrc/quant_cuda.cpp#L52-L74), [`gptq_quant_4bit_groups`](../csrc/quant_cuda.cpp#L80-L99), [`gptq_quant_4bit_v0`](../csrc/quant_cuda.cpp#L102-L105), [`gptq_quant_4bit_v0_groups`](../csrc/quant_cuda.cpp#L106-L108), [`gptq_quant_4bit_v1`](../csrc/quant_cuda.cpp#L109-L112), [`gptq_quant_4bit_v1_groups`](../csrc/quant_cuda.cpp#L113-L115) | Pybind11 host wrappers for `quant_cuda`. Validates CUDA/contiguous/dtype, clones `weight` so inputs are unmodified, allocates `[n_rows, 128]` global `err` scratchpad for `v0`, dispatches to `.cu` launchers. |
| [csrc/quant_cuda_kernel.cu](../csrc/quant_cuda_kernel.cu) | [`unpack_4bit_kernel`](../csrc/quant_cuda_kernel.cu#L10-L18), [`unpack_4bit_cuda`](../csrc/quant_cuda_kernel.cu#L20-L30), [`warp_reduce_min_max`](../csrc/quant_cuda_kernel.cu#L48-L55), [`block_reduce_min_max`](../csrc/quant_cuda_kernel.cu#L59-L82), [`gptq_quant_4bit_kernel_v0`](../csrc/quant_cuda_kernel.cu#L89-L199), [`gptq_quant_4bit_cuda_v0`](../csrc/quant_cuda_kernel.cu#L201-L217), [`batch_h_inv_idx`](../csrc/quant_cuda_kernel.cu#L238-L242), [`block_row_reduce_min_max`](../csrc/quant_cuda_kernel.cu#L246-L270), [`gptq_quant_4bit_kernel_v1`](../csrc/quant_cuda_kernel.cu#L279-L447), [`gptq_quant_4bit_cuda_v1`](../csrc/quant_cuda_kernel.cu#L449-L464) | CUDA kernels for 4-bit nibble unpacking and 4-bit GPTQ quantization (`v0` baseline and `v1` shared-memory + 2D block + register-tiled kernel). |

### Core Quantization & Model Modules (`src/`)
| File | Symbols | Description |
|---|---|---|
| [src/quant_common.py](../src/quant_common.py) | [`QuantConfig`](../src/quant_common.py#L14-L21), [`QuantParams`](../src/quant_common.py#L24-L26), [`QuantizedWeight`](../src/quant_common.py#L43-L60), [`QuantizedWeightPacked`](../src/quant_common.py#L63-L68), [`pack_4bit_quantized_weight`](../src/quant_common.py#L70-L85), [`unpack_4bit_quantized_weight`](../src/quant_common.py#L87-L102), [`QuantizedLinearLayer`](../src/quant_common.py#L109-L128), [`QuantizedLinearLayerPacked4`](../src/quant_common.py#L130-L162), [`LayerQuantizer`](../src/quant_common.py#L164-L173), [`QuantMethod`](../src/quant_common.py#L175-L180), [`capture_block_inputs`](../src/quant_common.py#L183-L231), [`quantize_model`](../src/quant_common.py#L241-L309), [`make_quant4_model`](../src/quant_common.py#L312-L319), [`load_quantized_opt_model`](../src/quant_common.py#L334-L354), [`save_quant_info_to_json`](../src/quant_common.py#L356-L388) | Shared data structures, protocols, 4-bit pack/unpack utilities, quantized linear layer wrappers, model quantization driver, checkpoint loader/saver. |
| [src/gptq_core.py](../src/gptq_core.py) | [`quantize`](../src/gptq_core.py#L14-L16), [`Quantizer`](../src/gptq_core.py#L19-L40), [`GPTQ`](../src/gptq_core.py#L44-L122) | Reference PyTorch GPTQ implementation: per-row min-max quantizer (asym/sym), running Hessian accumulation (`add_batch`), dead-column handling, `act_order` permutation, dampening + Cholesky $H^{-1}$, lazy-batch error compensation (`blocksize=128`), GPU-side loss accumulation. |
| [src/gptq_quantize.py](../src/gptq_quantize.py) | [`build_quantized_weight`](../src/gptq_quantize.py#L14-L30), [`GPTQLayerQuantizer`](../src/gptq_quantize.py#L32-L53), [`GPTQQuantMethod`](../src/gptq_quantize.py#L55-L66), [`GPTQLayerQuantizerCUDA_V0`](../src/gptq_quantize.py#L70-L124), [`GPTQQuantMethodCUDA_V0`](../src/gptq_quantize.py#L126-L137), [`GPTQLayerQuantizerCUDA_V1`](../src/gptq_quantize.py#L139-L141), [`GPTQQuantMethodCUDA_V1`](../src/gptq_quantize.py#L143-L146) | GPTQ CLI & backend adapters (`--method torch`, `cuda_v0`, `cuda_v1`). CUDA classes reuse `GPTQ.add_batch` + PyTorch Cholesky for `Hinv`, then call `quant_cuda`. |
| [src/rtn_quantize.py](../src/rtn_quantize.py) | [`RTNLayerQuantizer`](../src/rtn_quantize.py#L14-L31), [`RTNQuantMethod`](../src/rtn_quantize.py#L33-L41) | Round-to-nearest baseline CLI (no calibration, per-row only). |
| [src/opt_model_utils.py](../src/opt_model_utils.py) | [`get_opt`](../src/opt_model_utils.py#L11-L21), [`find_layers`](../src/opt_model_utils.py#L24-L33), [`find_linear_layers`](../src/opt_model_utils.py#L36-L37), [`OPTModelAdapter`](../src/opt_model_utils.py#L40-L53), [`create_blank_opt_model`](../src/opt_model_utils.py#L70-L87) | OPT loading helpers (skips weight init for fast load), recursive layer discovery, OPT decoder adapter, blank FP16 model construction for loading quantized checkpoints. |

### Data, Evaluation & Orchestration (`src/`)
| File | Symbols | Description |
|---|---|---|
| [src/run_utils.py](../src/run_utils.py) | [`resolve_model_name`](../src/run_utils.py#L29-L35), [`append_csv_rows`](../src/run_utils.py#L38-L45), [`bits_arg`](../src/run_utils.py#L48-L52), [`add_common_cli_args`](../src/run_utils.py#L55-L75), [`run_dir_name`](../src/run_utils.py#L78-L80), [`load_c4`](../src/run_utils.py#L83-L87), [`eval_rows`](../src/run_utils.py#L90-L102), [`run_quantization`](../src/run_utils.py#L105-L183) | Shared CLI args, `(model, bits)` sweep driver (supports `16` for FP16 baseline), checkpoint saving, and CSV reporting (`CSV_FIELDS`). |
| [src/data_c4.py](../src/data_c4.py) | [`hf_cache_dir`](../src/data_c4.py#L21-L22), [`get_tokenizer`](../src/data_c4.py#L36-L42), [`get_c4_eval`](../src/data_c4.py#L45-L64), [`get_c4_calib`](../src/data_c4.py#L67-L82), [`get_c4_train_eval`](../src/data_c4.py#L85-L103) | Downloads single `allenai/c4` English train (`00000-of-01024`) and val (`00000-of-00008`) shards via `hf_hub_download`; caches tokenized tensors under `$MYGPTQ_CACHE_ROOT/cache` (or `./cache`). |
| [src/eval_ppl.py](../src/eval_ppl.py) | [`evaluate_ppl`](../src/eval_ppl.py#L12-L29), [`evaluate_ppl_sequential`](../src/eval_ppl.py#L37-L106) | Whole-GPU and block-by-block CPU-offloaded perplexity evaluation on non-overlapping `seqlen` windows. |
| [src/evaluate.py](../src/evaluate.py) | [`main`](../src/evaluate.py#L19-L58) | Evaluates one or more saved `output/<run_dir>` checkpoints on C4 train/val PPL. |
| [src/run_c4_ppl.py](../src/run_c4_ppl.py) | [`main`](../src/run_c4_ppl.py#L48-L105) | Standalone FP16 baseline C4 PPL sweep across OPT sizes (`results/c4_ppl.csv`). |
| [src/datautils.py](../src/datautils.py) | [`get_wikitext2`](../src/datautils.py#L11-L31), [`get_ptb`](../src/datautils.py#L33-L53), [`get_c4`](../src/datautils.py#L55-L101), [`get_loaders`](../src/datautils.py#L164-L176) | Legacy dataset loaders copied from the official GPTQ repo (currently unreferenced by other `src/` scripts). |

### Tests (`tests/`)
| File | Symbols | Description |
|---|---|---|
| [tests/test_quant_cuda.py](../tests/test_quant_cuda.py) | [`test_unpack_4bit`](../tests/test_quant_cuda.py#L19-L30), [`gptq_hinv`](../tests/test_quant_cuda.py#L33-L41), [`test_gptq_quant_4bit`](../tests/test_quant_cuda.py#L47-L80), [`test_gptq_quant_4bit_groups`](../tests/test_quant_cuda.py#L83-L136) | Validates `unpack_4bit` (exact match) and `gptq_quant_4bit_{v0,v1}[_groups]` (asym & sym, odd partial tiles `(13, 200)` up to `(1024, 4096)`) against `gptq_core.GPTQ` on input immutability, code agreement, pre-flip scale/zero precision, and objective $\|(W - Q)X\|_F^2$. |

---

## 3. CUDA Kernel Design Comparison (`v0` vs `v1`)

Both GPTQ kernels operate on FP32 `weight` (`[n_rows, n_cols]`), FP32 upper-triangular `h_inv` (`[n_cols, n_cols]`), hardcoded `MAXQ_4BIT = 15.0f`, and `GPTQ_LAZY_BATCH_SIZE = 128`, outputting `uint8` codes `[n_rows, n_cols]` (unpacked). Both are templated on `<bool enable_groups>` with runtime `bool symmetric`.

| Aspect | `gptq_quant_4bit_kernel_v0` | `gptq_quant_4bit_kernel_v1` |
|---|---|---|
| **Grid / Block** | Grid `(n_rows, 1, 1)`, Block `(128, 1, 1)` (1 row/block) | Grid `(ceil(n_rows/8), 1, 1)`, Block `(128, 8, 1)` = 1024 threads (`__launch_bounds__(1024)`) |
| **Shared Memory** | Only tiny warp reduction arrays (`2 x 4` floats) | `batch_weight[8][128]` (4 KB) + `batch_err[8][128]` (4 KB) + packed upper-triangle `batch_h_inv[8256]` (~33 KB) + `row_scale[8]`/`row_zero[8]` (~41 KB total, fits 48 KB static SMEM -> 2 blocks/SM) |
| **Error Buffer (`err`)** | Global memory `[n_rows, 128]` allocated per call in `quant_cuda.cpp` | Shared memory `batch_err[8][128]` (no global scratchpad) |
| **Step 0 (Group Grid Fit)** | `block_reduce_min_max` over 128 threads/row | `block_row_reduce_min_max` (each warp stays within 1 row since `128 % 32 == 0`) |
| **Step 1 & 2 (In-Batch Quant + Update)** | Reads/writes global `weight`, `err`, `h_inv` on every column `0..127` | Entirely in shared memory; `batch_weight` never written back to global memory |
| **Step 3 (Lazy Trailing Update)** | 128 threads/row; each row independently reloads `h_inv` from global memory | Flat 1024-thread indexing across trailing columns; **8x register tiling** (`float dot_product[8]`) loads each `h_inv` element once (coalesced) and broadcasts `batch_err[row][k]` across all 8 rows |
| **PyTorch Bit-Parity Tricks** | `__fmul_rn(x_max - x_min, 1.0f / 15.0f)` and `rintf(__fdiv_rn(-x_min, scale))` to avoid `--use_fast_math` rounding drift (especially at symmetric `-7.5` ties) | Same IEEE-rounded intrinsics |

---

## 4. Common Commands & Workflows

```bash
# 1. Environment setup
uv venv --python 3.12 --managed-python .venv
uv pip install --python .venv -r requirements.txt --index-strategy unsafe-best-match
source .venv/bin/activate

# 2. Build & verify CUDA kernels (outputs src/quant_cuda*.so)
python setup_cuda.py build_ext --inplace
python tests/test_quant_cuda.py

# 3. Quantize & evaluate OPT models with GPTQ (PyTorch / CUDA v0 / CUDA v1)
python src/gptq_quantize.py --models 125m --bits 4 --method cuda_v1 --groupsize 128 --eval
python src/gptq_quantize.py --models 125m --bits 4 --method torch --act-order --eval
python src/gptq_quantize.py --models 6.7b --bits 4 --method cuda_v1 --offload-acts --sequential-eval --eval

# 4. RTN baseline / standalone FP16 baseline / evaluate saved checkpoints
python src/rtn_quantize.py --models 125m --bits 4 --eval
python src/run_c4_ppl.py --models 125m 1.3b
python src/evaluate.py output/opt-125m_gptq_cuda_v1_w4_g128
```

**Environment Variables:**
- `MYGPTQ_CACHE_ROOT` — root for `hf_cache/` and tokenized `cache/*.pt` in [src/data_c4.py](../src/data_c4.py#L15).
- `TORCH_CUDA_ARCH_LIST` — target GPU compute capabilities when building `quant_cuda` (e.g., `"8.6;12.0"`).

---

## 5. Constraints, Gotchas & Known TODOs

- **Silent CLI mismatches with CUDA backends ([`src/gptq_quantize.py`](../src/gptq_quantize.py#L70-L147)):**
  - `--act-order` is accepted on the CLI and recorded in `info.json`/CSV, **but is commented out / unimplemented** in `GPTQLayerQuantizerCUDA_V0` and `V1` (lines 101–104). Only `--method torch` applies `act_order`.
  - `--blocksize` is ignored by CUDA backends (hardcoded `GPTQ_LAZY_BATCH_SIZE = 128`).
  - `--bits` other than `4` are not handled by the CUDA kernels (`MAXQ_4BIT = 15.0f` is hardcoded, though 2/3-bit are accepted by `bits_arg`).
  - `--groupsize` on CUDA backends must be `-1` or `128` (asserted at line 120).
- **Unconditional CUDA extension import:** [src/gptq_quantize.py](../src/gptq_quantize.py#L68) executes `import quant_cuda` at module load time, so even `--method torch` requires building `quant_cuda` first.
- **Inference still uses PyTorch unpack/dequant:** [`QuantizedLinearLayerPacked4.forward`](../src/quant_common.py#L157-L162) unpacks and dequantizes weights in PyTorch on every forward pass. Neither `quant_cuda.unpack_4bit` nor a fused W4A16 matmul kernel is wired in yet ([docs/todo_list.md](./todo_list.md)).
- **4-bit packing constraints:** [`pack_4bit_quantized_weight`](../src/quant_common.py#L70-L85) requires even `in_features`; 3-bit compact packing is a TODO ([src/run_utils.py](../src/run_utils.py#L23)).
- **RTN grouping:** [`RTNLayerQuantizer`](../src/rtn_quantize.py#L25-L26) only supports `group_size=-1`.
- **OPT-specific assumptions:** [`quantize_model`](../src/quant_common.py#L291) hardcodes `model.decoder.layers.{i}.{name}`, and [`OPTModelAdapter`](../src/opt_model_utils.py#L40-L53) / [`evaluate_ppl_sequential`](../src/eval_ppl.py#L37-L106) are specific to Hugging Face OPT models.
- **Vestigial/untracked items:** `counter` parameter in `quant_cuda_kernel.cu` is unused (`nullptr`); [src/datautils.py](../src/datautils.py) is unused legacy code; `./gptq/` is an untracked/gitignored leftover containing only `__pycache__` and `.venv`.
