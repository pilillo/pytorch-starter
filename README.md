# PyTorch Starter: a pocket quickstart

This is a short, runnable path from **tensors** to **training models** to **fine-tuning LLMs** and **deploying** them. Each chapter is a quick-read `README.md` plus scripts you can run or open as notebooks.

## Quickstart
```bash
make setup        # uv sync with the llm/deploy/dev extras (Linux + NVIDIA GPU recommended, see chapters/00-setup)
make check-gpu    # torch / CUDA / GPU sanity check
uv run python chapters/05-training-loop/05_train.py
make notebooks    # generate Jupyter notebooks from the scripts into notebooks/
make smoke        # run every script in tiny mode (minutes)
```

## Chapters
| # | Chapter | You'll learn | Time |
|---|---|---|---|
| 00 | [Setup](chapters/00-setup) | install, GPU check, remote workflow | 10′ |
| 01 | [Tensors](chapters/01-tensors) | shapes, dtypes, devices, broadcasting, views, einsum | 20′ |
| 02 | [Autograd](chapters/02-autograd) | backward, grad accumulation, no_grad, custom Functions | 15′ |
| 03 | [nn.Module](chapters/03-nn-module) | building models, params/buffers, train/eval, hooks, save/load | 15′ |
| 04 | [Data](chapters/04-data) | Dataset, DataLoader, collate, samplers, workers | 15′ |
| 05 | [Training loop](chapters/05-training-loop) | **the template**: loop, schedulers, eval, checkpoint/resume | 20′ |
| 06 | [Vision](chapters/06-vision) | CNNs, augmentation, transfer learning | 20′ |
| 07 | [Transformers from scratch](chapters/07-transformers-from-scratch) | attention, a mini GPT, sampling; Llama-style block (RoPE, RMSNorm, SwiGLU, GQA) and KV cache | 40′ |
| 08 | [Performance](chapters/08-performance) | bf16/AMP, torch.compile, accumulation, checkpointing, profiler | 20′ |
| 09 | [Distributed](chapters/09-distributed) | DDP, FSDP2, torchrun | 15′ |
| 10 | [Hugging Face](chapters/10-huggingface) | tokenizers, AutoModel, generate, datasets, Trainer | 20′ |
| 11 | [LLM fine-tuning](chapters/11-llm-finetuning) | LoRA, QLoRA, SFT with TRL, eval, merging | 30′ |
| 12 | [Deployment](chapters/12-deployment) | safetensors, torch.export, ONNX, quantization, FastAPI | 20′ |
| 13 | [Debugging](chapters/13-debugging-pitfalls) | error → fix table, classic and silent bugs reproduced | 15′ |
| 14 | [LLM serving](chapters/14-llm-serving) | prefill vs decode, TTFT/throughput, streaming, vLLM + LoRA | 25′ |
| 15 | [Tabular & time series](chapters/15-tabular-timeseries) | categorical embeddings, gradient-boosting baseline, windows, time splits, LSTM/Conv1d, packing | 25′ |
| 16 | [Evaluation & metrics](chapters/16-evaluation) | splits, cross-validation, imbalance, precision/recall/PR-AUC, thresholds, calibration | 20′ |
| 17 | [Making training work](chapters/17-training-recipes) | under/overfitting, init, norm layers, regularization, LR range test, hyperparameter search | 20′ |

**Short on time?** [`CHEATSHEET.md`](CHEATSHEET.md) is the whole thing on one page.

## Paths
- **"I need to train a model":** 01 → 02 → 03 → 04 → **05** → 06 or 07 → 08 → 16 → 17
- **"I have tabular data or time series":** 01 → 04 → **05** → **15** → 16 → 17
- **"I need to fine-tune an LLM":** 01 (skim) → **05** → 10 → **11** → 12, then [llm-tuning-playground](https://github.com/pilillo/llm-tuning-playground) for SFT, DPO and GRPO driven by configs
- **"I need to serve an LLM":** 07 (incl. 07b) → 10 → **14** → 12 (quantization)
- **"My training is broken or slow":** 13 → 17 → 08

## Conventions
- **Scripts are notebooks too:** they use [jupytext](https://jupytext.readthedocs.io) `# %%` cells. `make notebooks` generates `notebooks/` from them (gitignored), so edit the `.py` scripts: they're the source of truth.
- **Smoke mode:** `SMOKE=1` shrinks data, models and steps. That's how `make smoke` tests everything quickly.
- **Helpers:** `pts/` holds a few tiny ones (`get_device`, `seed_everything`, `Timer`, …). Read them; they're short.
- **Where files go:** datasets download to `data/`, checkpoints and exports go to `outputs/` (both gitignored).
