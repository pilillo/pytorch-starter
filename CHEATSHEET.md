# PyTorch cheat sheet

## Tensors
```python
x = torch.randn(B, C, device=device, dtype=torch.float32)   # zeros/ones/arange/full/*_like
x.shape, x.dtype, x.device;  x.to(device);  x.float() / .long() / .bfloat16()
x.view(B, -1) / .reshape / .flatten(1) / .unsqueeze(0) / .squeeze(-1) / .permute(0, 2, 1) / .mT
torch.cat([a, b], 0);  torch.stack([a, b], 0);  x.chunk(3, -1)
x[mask];  x.gather(1, idx);  torch.where(c, a, b);  x.argmax(-1);  x.sum(1, keepdim=True)
a @ b;  torch.einsum("bij,bjk->bik", a, b);  x.clone();  x.detach().cpu().numpy();  x.item()
```

## Model
```python
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, n_out))
    def forward(self, x):
        return self.body(x)                      # return LOGITS for classification
model = Net().to(device)
```

## Data
```python
loader = DataLoader(ds, batch_size=64, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
```

## Training loop
```python
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=epochs * len(loader))
for epoch in range(epochs):
    model.train()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model(x), y)  # y: int64 (B,)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
    model.eval()
    with torch.inference_mode():
        ...                                      # validation
```
| Task | Loss |
|---|---|
| multi-class | `F.cross_entropy(logits, y_long)` |
| binary / multi-label | `F.binary_cross_entropy_with_logits(logits, y_float)` |
| regression | `F.mse_loss` / `F.huber_loss` |

## Save / load
```python
torch.save(model.state_dict(), "m.pt");  model.load_state_dict(torch.load("m.pt", map_location=device))
torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": e}, "ckpt.pt")   # to resume
ep = torch.export.export(model.eval(), (x,));  torch.export.save(ep, "m.pt2")                 # deploy
```

## Speed and memory
```python
torch.set_float32_matmul_precision("high")       # TF32
model = torch.compile(model)                     # 1.2–2x
loss = loss / k; loss.backward(); step every k   # gradient accumulation
checkpoint(block, x, use_reentrant=False)        # activation checkpointing
torch.cuda.max_memory_allocated() / 2**30        # peak GiB
```

## Multi-GPU
```bash
torchrun --nproc_per_node=N train.py   # init_process_group("nccl") + DDP(model) + DistributedSampler
```

## LLM fine-tuning (LoRA / QLoRA)
```python
tok = AutoTokenizer.from_pretrained(name); tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="auto")
#  QLoRA: quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
#             bnb_4bit_compute_dtype=torch.bfloat16)  + prepare_model_for_kbit_training(model)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"))
# data: {"prompt": [{"role":"user",...}], "completion": [{"role":"assistant",...}]}
SFTTrainer(model=model, args=SFTConfig(output_dir="out", learning_rate=2e-4, bf16=True, max_length=1024),
           train_dataset=ds, processing_class=tok).train()
model.save_pretrained("adapter");  merged = model.merge_and_unload()
# inference: tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
```

## LLM serving
```bash
vllm serve <model> --enable-lora --lora-modules name=adapter_dir   # OpenAI API on :8000 (ch14)
vllm bench serve --model <model> --dataset-name random --max-concurrency 16   # TTFT / TPOT / throughput
```
- **Decode is memory-bound:** tok/s per stream ≤ bandwidth / weight bytes. Quantize weights, batch users.
- **KV cache bytes** = 2 · layers · kv_heads · head_dim · tokens · bytes (07b). It caps concurrency.

## Tables, time series, evaluation
```python
emb = nn.Embedding(n_values + 1, min(32, (n_values + 1) // 2))  # id 0 = unknown; fit vocab/scalers on TRAIN only
out, h_n = nn.GRU(F, H, batch_first=True)(x)    # out (B,T,H); h_n (layers,B,H): not batch-first
pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)   # variable lengths
nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n_neg / n_pos]))            # imbalance (or tune the threshold)
probs = (logits / T).softmax(-1)                # temperature scaling: fit T on val NLL; accuracy unchanged
```
- **Baselines first:** gradient-boosted trees on tables, seasonal naive on time series, "always majority" for classes.
- **Split by time or group** when rows aren't independent. Train fits, val chooses, test reports once.
- **Rare positives:** report precision, recall, PR-AUC; pick the threshold on validation.
- **Underfit** (train and val bad): bigger model, tune LR. **Overfit** (gap): data, augmentation, weight decay, dropout.
- **LR range test:** raise LR exponentially, start ~10× below the loss minimum. Random search on a log scale.

## When things break
- **Overfit one batch.** Check `print(x.shape, x.dtype, x.device)`.
- **Initial loss sanity check:** ≈ `ln(C)` for C classes.
- **NaN:** lower the LR, clip grads, use bf16, `torch.autograd.set_detect_anomaly(True)`.
- **`device-side assert`:** a label or index is out of range. Run on CPU to see it.
- **Slow:** profile, add loader workers, avoid `.item()` in the loop.
- **Full table:** [chapter 13](chapters/13-debugging-pitfalls).
