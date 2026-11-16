# Python environment / dependencies (info migrated from experiments on GPTQ original repo)

**Env Manager Decision: use [uv](https://docs.astral.sh/uv/) with a uv-managed Python in a repo-local `.venv`.**
- It installs to `~/.local/bin` without root, so it should also work in CSIL home directories (**TODO: need to test**).
- uv-managed CPython ships with `Python.h`, so the extension builds without `python3-dev`.
- It handles the PyTorch CUDA wheel index. uv creates `.venv/.gitignore`, so the venv stays out of git.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 --managed-python .venv
uv pip install --python .venv -r requirements.txt --index-strategy unsafe-best-match
```

`--index-strategy unsafe-best-match` is required: without it uv refuses to mix packages from the PyTorch
index and PyPI, and resolution fails.

Pinned versions (`requirements.txt`): torch 2.14.1+cu130, transformers 5.20.2, datasets 5.1.0,
huggingface_hub 2.2.0, plus accelerate, sentencepiece, protobuf, numpy, ninja and setuptools.

**Why `cu130` and not the newer `cu132` torch wheel:** the extension is compiled with the system `nvcc`
(13.0), and torch's C++ extension builder requires the CUDA major/minor version to match the toolkit
torch was built with. The driver (580) also only advertises CUDA 13.0.

Disk footprint: `.venv` 5.7 GB, uv cache 5.6 GB (`~/.cache/uv`), HF cache 20 GB after the OPT-6.7B
download (`~/.cache/huggingface`). On CSIL, set `HF_HOME` to a scratch disk if the home quota is small.
