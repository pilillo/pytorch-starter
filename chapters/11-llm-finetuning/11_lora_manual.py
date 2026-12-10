# %% [markdown]
# # 11 · LoRA fine-tuning with a plain PyTorch loop
# `uv run python 11_lora_manual.py [--model Qwen/Qwen2.5-1.5B-Instruct]`

# %%
import argparse

import torch
from peft import LoraConfig, get_peft_model
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from pts import get_device, native_bf16, out_dir, seed_everything, smoke
from pts.toy_tasks import evaluate, make_examples

p = argparse.ArgumentParser()
p.add_argument("--model", default=smoke("Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-135M-Instruct"))
p.add_argument("--epochs", type=int, default=1)
p.add_argument("--lr", type=float, default=2e-4)
args = p.parse_known_args()[0]

seed_everything(0)
device = get_device()
bf16 = native_bf16(device)  # older GPUs train in fp32 (fp16 training would need a GradScaler)
dtype = torch.bfloat16 if bf16 else torch.float32

tok = AutoTokenizer.from_pretrained(args.model)
tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)

train_ex = make_examples(smoke(1000, 32), "train")
eval_ex = make_examples(smoke(100, 8), "eval")

# %% Baseline: how does the untouched model do?
print(f"BEFORE: exact match = {evaluate(model, tok, eval_ex):.0%}")

# %% Tokenize with the chat template; mask the prompt with -100
def encode(ex):
    user = [{"role": "user", "content": ex["prompt"]}]
    full = user + [{"role": "assistant", "content": ex["completion"]}]
    prompt_ids = tok.apply_chat_template(user, add_generation_prompt=True, return_dict=True)["input_ids"]
    full_ids = tok.apply_chat_template(full, return_dict=True)["input_ids"]
    assert full_ids[: len(prompt_ids)] == prompt_ids, "template must extend the prompt"
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]  # loss only on the answer
    return torch.tensor(full_ids), torch.tensor(labels)


def collate(batch):
    ids, labels = zip(*batch)
    mask = pad_sequence([torch.ones(len(i), dtype=torch.long) for i in ids], batch_first=True)  # 1 = real token
    ids = pad_sequence(ids, batch_first=True, padding_value=tok.pad_token_id)  # right padding
    labels = pad_sequence(labels, batch_first=True, padding_value=-100)
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


data = [encode(ex) for ex in train_ex]
loader = DataLoader(data, batch_size=8, shuffle=True, collate_fn=collate)
print("example (prompt masked):", tok.decode([t for t in data[0][1].tolist() if t != -100]))

# %% Wrap with LoRA: base frozen, small adapters trainable
lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
model = get_peft_model(model, lora)
model.print_trainable_parameters()

# %% Train
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
total = args.epochs * len(loader)
sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=int(0.05 * total), num_training_steps=total)
model.train()
for epoch in range(args.epochs):
    for step, batch in enumerate(loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
            loss = model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % smoke(20, 2) == 0:
            print(f"epoch {epoch} step {step}/{len(loader)} loss {loss.item():.4f}")

# %% After training
print(f"AFTER: exact match = {evaluate(model, tok, eval_ex):.0%}")

# %% Save the adapter (MBs) / merge into the base for deployment
adapter_dir = out_dir("11") / "lora_adapter"
model.save_pretrained(adapter_dir)
print("adapter saved ->", adapter_dir)
# Reload later:  PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(base), adapter_dir)
merged = model.merge_and_unload()  # plain transformers model, no peft needed at inference
# merged.save_pretrained(out_dir("11") / "merged"); tok.save_pretrained(...)
