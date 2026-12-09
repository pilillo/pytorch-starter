"""A tiny synthetic fine-tuning task with an exact, checkable answer (used in ch11).

Task: "extract name, age, city as JSON". Base models answer chatty / in code fences;
after a few hundred LoRA steps they answer with exactly {"name": ..., "age": ..., "city": ...}.
Eval names/cities are disjoint from train ones, so we measure generalization, not memorization.
"""

import json
import random

import torch

_NAMES = ["Maria", "Luca", "Aisha", "Kenji", "Olga", "Pedro", "Fatima", "John", "Ingrid", "Ravi",
          "Chloe", "Mateo", "Yuki", "Amara", "Sven", "Leila", "Diego", "Nora", "Tariq", "Elena"]
_CITIES = ["Lisbon", "Milan", "Nairobi", "Osaka", "Krakow", "Lima", "Cairo", "Boston", "Bergen", "Pune",
           "Lyon", "Bogota", "Sapporo", "Accra", "Malmo", "Tunis", "Seville", "Dublin", "Doha", "Porto"]
_TEMPLATES = [
    "{name} is {age} years old and lives in {city}.",
    "Meet {name}, a {age}-year-old from {city}.",
    "{name} ({age}) moved to {city} last year.",
    "Living in {city}, {name} just turned {age}.",
    "At {age}, {name} still calls {city} home.",
    "Our new colleague {name} is based in {city} and is {age}.",
]
INSTRUCTION = "Extract the person's name, age and city from the text. Reply with JSON only.\nText: "


def make_examples(n: int, split: str = "train", seed: int = 0) -> list[dict]:
    """-> [{"prompt": str, "completion": str}, ...]"""
    rng = random.Random(seed + (0 if split == "train" else 1))
    half = len(_NAMES) // 2
    names = _NAMES[:half] if split == "train" else _NAMES[half:]
    cities = _CITIES[:half] if split == "train" else _CITIES[half:]
    out = []
    for _ in range(n):
        p = {"name": rng.choice(names), "age": rng.randint(18, 90), "city": rng.choice(cities)}
        text = rng.choice(_TEMPLATES).format(**p)
        out.append({"prompt": INSTRUCTION + text, "completion": json.dumps(p)})
    return out


def exact_match(pred: str, gold: str) -> bool:
    try:
        return json.loads(pred.strip()) == json.loads(gold)
    except json.JSONDecodeError:
        return False


@torch.no_grad()
def evaluate(model, tok, examples: list[dict], batch_size: int = 16, show: int = 2) -> float:
    """Greedy-generate answers in batches (left padding) and return exact-match accuracy."""
    model.eval()
    tok.padding_side = "left"
    hits = 0
    for i in range(0, len(examples), batch_size):
        chunk = examples[i : i + batch_size]
        prompts = [tok.apply_chat_template([{"role": "user", "content": ex["prompt"]}],
                                           add_generation_prompt=True, tokenize=False) for ex in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=48, do_sample=False, pad_token_id=tok.pad_token_id)
        preds = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for ex, pred in zip(chunk, preds):
            hits += exact_match(pred, ex["completion"])
            if show > 0:
                print(f"  {ex['prompt'].splitlines()[-1]!r}\n    -> {pred.strip()[:100]!r}")
                show -= 1
    tok.padding_side = "right"
    return hits / len(examples)
