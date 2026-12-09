# 00 · Setup

**Goal:** a working PyTorch + CUDA environment and a way to run code on the GPU box.

## Which machine?
| Machine | Status |
|---|---|
| Linux + NVIDIA GPU (the Ryzen) | ✅ main target: everything runs |
| Apple Silicon Mac | ✅ core chapters run on `mps` (no CUDA-only features like bitsandbytes or NCCL) |
| Intel Mac | ❌ wheels stop at torch 2.2: use it as an editor only (`make lint`) |

## Install (Linux + NVIDIA)
```bash
nvidia-smi                       # 1. a driver must be installed (Ubuntu: sudo ubuntu-drivers install)
curl -LsSf https://astral.sh/uv/install.sh | sh   # 2. uv
make setup                       # 3. uv sync --all-extras  (creates .venv)
make check-gpu                   # 4. should print "CUDA available: True"
```
- **You only need the NVIDIA driver.** The PyPI torch wheel bundles the CUDA runtime and cuDNN. Install the CUDA toolkit only if you compile custom extensions.
- **Need a specific CUDA build** (for an old driver, say)? Use the PyTorch index:
  `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`
- **Hugging Face:** run `uv run hf auth login` for gated models (Llama, …). Set `HF_HOME=/big/disk/hf` to move the model cache.

## Working remotely on the Ryzen
- **VS Code Remote-SSH** (recommended): open the repo *on* the Ryzen. The terminal, notebooks and debugger all run there.
- **git:** push from the laptop, `git pull` on the Ryzen.
- **Long runs:** start them inside `tmux` so they survive SSH drops. Watch the GPU with `watch -n1 nvidia-smi` or `nvtop`.

## How to use this repo
Each chapter has a `README.md` (concepts and recipes) and one or more `NN_*.py` scripts.
- **Run a script:** `uv run python chapters/01-tensors/01_tensors.py`
- **Open as a notebook:** run `make notebooks`, then open `notebooks/01-tensors/01_tensors.ipynb`
- **Smoke-test everything:** `make smoke` (runs every script with `SMOKE=1`)
