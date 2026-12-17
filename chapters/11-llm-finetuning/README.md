# 11 · Fine-tuning LLMs (LoRA / QLoRA / SFT)

## Which method?
- **Full fine-tuning:** updates every weight. It's the best quality, but needs about 16 bytes/param of VRAM (weights, grads and AdamW state). Rarely worth it on one GPU.
- **LoRA:** freezes the model and learns small low-rank updates `W + (α/r)·B·A` on the linear layers. That's ~0.1–1% of params trainable, and the adapters are only a few MB.
- **QLoRA:** LoRA on a **4-bit (NF4) quantized** frozen base (bitsandbytes). It's how 7–8B models fit on a consumer GPU.

| Model size | Full FT (bf16 + AdamW) | LoRA (bf16) | QLoRA (4-bit) |
|---|---|---|---|
| 0.5B | ~8 GB | ~3 GB | ~2 GB |
| 1.5B | ~24 GB | ~6 GB | ~4 GB |
| 7–8B | ~120 GB | ~20 GB | ~8–10 GB |
| 13–14B | ~220 GB | ~32 GB | ~14 GB |

These are rough figures for short sequences (~512 tokens) with gradient checkpointing. Longer sequences or bigger batches need more activation memory.

## The recipe (SFT = supervised fine-tuning)
1. **Data:** pairs of `{prompt, completion}`, or a list of chat `messages`. Quality beats quantity: a few hundred to a few thousand clean examples.
2. **Format** with the model's **chat template**, the same one used at inference.
3. **Mask the prompt:** set label = `-100` on prompt tokens so the loss only covers the answer.
4. **LoRA config:** `r=16, lora_alpha=32, dropout=0.05, target_modules="all-linear"`.
5. **Train:**
   - Settings: LR `1e-4…2e-4`, 1–3 epochs, cosine schedule + warmup, bf16.
   - Gradient checkpointing for bigger models.
   - Many short examples? Turn on `packing=True` (SFTConfig) to fill each sequence and stop paying for padding.
6. **Evaluate on held-out data with generation,** not just loss.
   - Task metric first (exact match, F1, unit tests: whatever "correct" means for you).
   - Check you didn't break general skills: [`lm-eval-harness`](https://github.com/EleutherAI/lm-evaluation-harness) on a few benchmarks, before vs after.
   - LLM-as-judge for open-ended answers: useful but biased (length, position, self-preference). Validate it against a few human labels.
7. **Ship the result:**
   - Save the adapter: `model.save_pretrained(dir)`.
   - Or merge it: `model.merge_and_unload()` gives a plain model for vLLM, llama.cpp, etc.
   - **After QLoRA, don't merge into the 4-bit base.** Reload the base in bf16, load the adapter on top (`PeftModel.from_pretrained`), then merge.

## Scripts
- **`11_lora_manual.py`:** LoRA with a **plain PyTorch loop**, so you can see every step (masking, collate, loop). Expect exact-match accuracy to jump from ~0–30% to ~90–100% (measured: 0% → 91% with the default Qwen2.5-0.5B, 1 epoch, fp32 on a GTX 1080).
- **`11b_qlora_sft.py`:** the same task with **QLoRA + TRL `SFTTrainer`**. This is the practical day-to-day setup.
- **Changing model:** both take `--model`. Try `Qwen/Qwen2.5-1.5B-Instruct`, `meta-llama/Llama-3.2-1B-Instruct` or `Qwen/Qwen2.5-7B-Instruct` (QLoRA).

## Gotchas
- **No `pad_token`?** Set `tok.pad_token = tok.eos_token`, then **build labels from the unpadded sequence** (as `11_lora_manual.py` does).
  - If you instead mask labels with `labels[input_ids == pad_id] = -100`, every EOS gets masked too. The model never learns to stop and rambles until `max_new_tokens`.
- **Gradient accumulation:** the loss is per token, so micro-batches with different numbers of answer tokens must be normalized by the total token count (ch08). Recent `Trainer`/TRL versions do this; hand-written loops usually don't.
- **Generation:** use left padding, `do_sample=False` for eval, and `pad_token_id=`.
- **Gradient checkpointing with PEFT:**
  - Call `model.enable_input_require_grads()` and pass `use_reentrant=False`.
  - Set `model.config.use_cache=False` while training.
- **Loss goes to 0 fast and outputs get weird:** overfitting. Lower the epochs or LR, or add data.
- **Data quirks show up in outputs:** the model learns whatever your data does, including its formatting mistakes. Inspect samples before training.
- **Going further:**
  - [llm-tuning-playground](https://github.com/pilillo/llm-tuning-playground) is the follow-up: SFT, DPO and GRPO with LoRA/QLoRA, driven by YAML configs, with before/after evaluation, chat and merging. It runs on CUDA, Apple Silicon or CPU.
  - `trl` also has `DPOTrainer` (preference tuning) and `GRPOTrainer` (RL with rewards).
  - `unsloth` speeds up single-GPU fine-tuning.
  - `vLLM` handles fast serving.
