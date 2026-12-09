# %% [markdown]
# # 10b · Fine-tune an encoder for sentiment with `Trainer`
# DistilBERT on SST-2: expect ~90% validation accuracy after 2 epochs (a few minutes on a GPU).

# %%
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from pts import is_smoke, out_dir, smoke

MODEL = smoke("distilbert-base-uncased", "prajjwal1/bert-tiny")

ds = load_dataset("stanfordnlp/sst2")  # columns: idx, sentence, label
if is_smoke():
    ds["train"], ds["validation"] = ds["train"].select(range(64)), ds["validation"].select(range(32))

tok = AutoTokenizer.from_pretrained(MODEL)
ds = ds.map(lambda b: tok(b["sentence"], truncation=True, max_length=128), batched=True)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL, num_labels=2, id2label={0: "negative", 1: "positive"}, label2id={"negative": 0, "positive": 1})


def compute_metrics(pred):
    logits, labels = pred
    return {"accuracy": float((np.argmax(logits, -1) == labels).mean())}


args = TrainingArguments(
    output_dir=str(out_dir("10b")),
    per_device_train_batch_size=32,
    per_device_eval_batch_size=128,
    learning_rate=3e-5,
    num_train_epochs=smoke(2, 1),
    warmup_steps=smoke(100, 0),
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="no",
    logging_steps=smoke(100, 2),
    bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    report_to="none",  # or "tensorboard" / "wandb"
)
trainer = Trainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["validation"],
                  processing_class=tok, data_collator=DataCollatorWithPadding(tok),  # pads per batch
                  compute_metrics=compute_metrics)
trainer.train()
print(trainer.evaluate())
