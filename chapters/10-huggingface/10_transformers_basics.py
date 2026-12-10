# %% [markdown]
# # 10 · transformers & datasets essentials

# %%
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from pts import fast_dtype, get_device, smoke

device = get_device()
dtype = fast_dtype(device)  # bf16 on Ampere+, fp16 on Volta/Turing, fp32 on older GPUs and CPU
MODEL = smoke("Qwen/Qwen2.5-0.5B-Instruct", "HuggingFaceTB/SmolLM2-135M-Instruct")

# %% Tokenizer: text <-> ids
tok = AutoTokenizer.from_pretrained(MODEL)
enc = tok("PyTorch is fun", return_tensors="pt")
print(enc["input_ids"], tok.convert_ids_to_tokens(enc["input_ids"][0]))
print(tok.decode(enc["input_ids"][0]))

# %% Batches need padding + attention_mask
tok.pad_token = tok.pad_token or tok.eos_token
batch = tok(["short", "a much longer sentence here"], padding=True, return_tensors="pt")
print(batch["attention_mask"])

# %% Load the model (a regular nn.Module)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device)
print(type(model).__name__, f"{model.num_parameters() / 1e6:.0f}M params")

# %% Forward pass: logits + built-in next-token loss when labels are given
ids = enc["input_ids"].to(device)
out = model(input_ids=ids, labels=ids)
print("logits", tuple(out.logits.shape), "loss", round(out.loss.item(), 3))  # (B, T, vocab)

# %% Chat template + generate
messages = [{"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "What does loss.backward() do in PyTorch? One sentence."}]
inputs = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                 return_dict=True).to(device)
gen = model.generate(**inputs, max_new_tokens=smoke(80, 10), do_sample=True, temperature=0.7, top_p=0.9)
print(tok.decode(gen[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))  # strip the prompt

# %% Batched generation: LEFT padding for decoder-only models
tok.padding_side = "left"
prompts = [tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False)
           for q in ["Name a prime number.", "What is the capital of Italy?"]]
enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
gen = model.generate(**enc, max_new_tokens=smoke(20, 5), do_sample=False, pad_token_id=tok.pad_token_id)
for text in tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True):
    print("->", text.strip())

# %% datasets: build / load, map (batched), filter, split
ds = Dataset.from_dict({"text": ["good movie", "bad plot", "great acting", "boring"], "label": [1, 0, 1, 0]})
# ds = load_dataset("stanfordnlp/sst2", split="train")   # from the hub
# ds = load_dataset("json", data_files="my_data.jsonl")  # from local files
ds = ds.map(lambda b: tok(b["text"]), batched=True)
ds = ds.filter(lambda ex: len(ex["input_ids"]) < 64)
splits = ds.train_test_split(test_size=0.5, seed=0)
print(splits)
print("10 OK")
