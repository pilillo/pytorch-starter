# %% [markdown]
# # 11b · QLoRA + TRL SFTTrainer (CUDA only)
# 4-bit base model + LoRA adapters, trained with TRL. Same task as 11, ~10 lines of training code.
# `uv run python 11b_qlora_sft.py --model Qwen/Qwen2.5-7B-Instruct`  (fits in ~10 GB)

# %%
import argparse
import sys

import torch

from pts import fast_dtype, out_dir, seed_everything, smoke
from pts.toy_tasks import evaluate, make_examples

if not torch.cuda.is_available():
    print("QLoRA (bitsandbytes 4-bit) needs an NVIDIA GPU - skipping")
    sys.exit(0)

from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

p = argparse.ArgumentParser()
p.add_argument("--model", default=smoke("Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-135M-Instruct"))
args = p.parse_known_args()[0]
seed_everything(0)

# %% Load the base model in 4-bit NF4. Weights are stored in 4 bits, matmuls run in `compute` precision.
compute = fast_dtype(torch.device("cuda"))  # bf16 on Ampere+, fp16 on Volta/Turing, fp32 on older GPUs
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=compute, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, dtype=compute,
                                             device_map={"": 0})
tok = AutoTokenizer.from_pretrained(args.model)
tok.pad_token = tok.pad_token or tok.eos_token
print(f"GPU memory after loading: {torch.cuda.memory_allocated() / 2**30:.2f} GiB")

eval_ex = make_examples(smoke(100, 8), "eval")
print(f"BEFORE: exact match = {evaluate(model, tok, eval_ex):.0%}")

# %% LoRA on top of the quantized model
model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                         target_modules="all-linear", task_type="CAUSAL_LM"))
model.print_trainable_parameters()

# %% Data in TRL's conversational prompt/completion format -> loss on the completion only
train_ds = Dataset.from_list([
    {"prompt": [{"role": "user", "content": ex["prompt"]}],
     "completion": [{"role": "assistant", "content": ex["completion"]}]}
    for ex in make_examples(smoke(1000, 32), "train")
])

cfg = SFTConfig(
    output_dir=str(out_dir("11b")),
    num_train_epochs=1,
    max_steps=smoke(-1, 4),
    per_device_train_batch_size=8,
    gradient_accumulation_steps=1,
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_steps=smoke(10, 0),
    max_length=256,
    bf16=compute == torch.bfloat16,
    fp16=compute == torch.float16,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=smoke(10, 1),
    save_strategy="no",
    report_to="none",
)
trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds, processing_class=tok)
trainer.train()

# %% Evaluate + save adapter
model.config.use_cache = True
print(f"AFTER: exact match = {evaluate(model, tok, eval_ex):.0%}")
trainer.save_model(str(out_dir("11b") / "adapter"))

# %% Merging a QLoRA adapter: reload the base in bf16 (NOT 4-bit), attach the adapter, then merge
#   from peft import PeftModel
#   base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
#   merged = PeftModel.from_pretrained(base, out_dir("11b") / "adapter").merge_and_unload()
#   merged.save_pretrained(out_dir("11b") / "merged"); tok.save_pretrained(out_dir("11b") / "merged")
