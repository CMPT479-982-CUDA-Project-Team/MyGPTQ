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
