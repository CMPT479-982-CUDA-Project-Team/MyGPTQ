# Python environment / dependencies

**Env Manager Decision: use [uv](https://docs.astral.sh/uv/) with `pyproject.toml`, `uv.lock`, and a uv-managed Python 3.12 in a repo-local `.venv`.**
- Installs to `~/.local/bin` without root (verified on CSIL home directories).
- uv-managed CPython ships with `Python.h`, so the CUDA extension builds without `python3-dev`.
- `pyproject.toml` scopes `torch` explicitly to the PyTorch CUDA wheel index (`explicit = true`), so other packages resolve from PyPI without needing `--index-strategy unsafe-best-match`.
- `.python-version` pins Python `3.12` so `uv sync` always creates a compatible venv.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --managed-python
```

Run commands with `uv run python ...` (which automatically puts `.venv/bin`, including `ninja`, on `PATH`) or after `source .venv/bin/activate`.

**Target environment (`torch==2.14.1+cu132`):**
- **Group target (CSIL, RTX 2000 Ada / `sm_89`):** driver `595.91` (CUDA 13.2), system `nvcc` `13.3`. `cu132` matches CSIL's driver CUDA version and builds cleanly with `nvcc 13.3` (PyTorch's `cpp_extension` only requires a CUDA major-version match, so `13.3` vs `13.2` only emits a benign minor-mismatch warning).
- **Note for older drivers (e.g. driver 580 / CUDA 13.0):** `cu132` requires a driver supporting CUDA 13.2+. On driver 580 machines, either update the NVIDIA driver or switch the index/pin in `pyproject.toml` to `cu130`.

Disk footprint: `.venv` ~5.7 GB, uv cache ~5.6 GB (`~/.cache/uv`), HF cache ~20 GB after the OPT-6.7B
download (`~/.cache/huggingface`). On CSIL, set `UV_CACHE_DIR` / `HF_HOME` (or `MYGPTQ_CACHE_ROOT`) to a local scratch disk if the home quota is small.
