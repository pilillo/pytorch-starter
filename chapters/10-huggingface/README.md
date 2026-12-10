# 10 · Hugging Face: transformers + datasets

HF models are ordinary `nn.Module`s. Everything from ch01–08 applies to them; HF adds standard loading, tokenizers and a `Trainer`.

## Key ideas
- **Auto classes** load the right architecture from a hub id:
  - `AutoTokenizer`
  - `AutoModelForCausalLM` (LLMs)
  - `AutoModelForSequenceClassification` and other heads
- **Tokenizer:** text ↔ `input_ids`, plus an `attention_mask` (1 = real token, 0 = padding).
  - **Padding side:** **left** for batched generation with decoder-only models, right for training.
- **Loading dtype and placement:**
  - Load in `dtype=torch.bfloat16` to halve memory.
  - `device_map="auto"` spreads big models across GPUs and CPU.
- **Loss:** pass `labels=input_ids` and the model computes the shifted next-token loss itself. Positions labelled `-100` are ignored, which is how prompts get masked (ch11).
- **Chat models:**
  - Always format input with `tokenizer.apply_chat_template(messages, add_generation_prompt=True)`. Every model family uses different special tokens.
  - `generate()` takes `max_new_tokens`, `do_sample`, `temperature`, `top_p`, `repetition_penalty`.
- **`datasets`:**
  - `load_dataset(hub_id_or_"json"/"csv")`, then `.map(fn, batched=True)`, `.filter`, `.train_test_split`.
  - Datasets are Arrow-backed and memory-mapped, so they're cheap on RAM.
  - Too big to download? `load_dataset(..., streaming=True)` gives an iterable you `.map`/`.shuffle(buffer_size=...)` on the fly.
- **`Trainer` / `TrainingArguments`:** the ch05 loop, plus AMP, gradient accumulation, DDP/FSDP, logging and checkpointing. Choose by task:
  - quick standard fine-tunes: `Trainer`
  - custom research loops: plain PyTorch
  - LLM SFT/DPO: TRL (ch11)

## Where things live
- **Cache:** `~/.cache/huggingface` (set `HF_HOME` to move it).
- **Gated models:** `hf auth login`.
- **Offline use:** `HF_HUB_OFFLINE=1`.
