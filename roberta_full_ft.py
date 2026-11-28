"""Full fine-tuning of roberta-base on SST-2 (100 / 500 / 2000 train examples)."""
import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          Trainer, TrainingArguments)

data = load_dataset("nyu-mll/glue", "sst2")
train = data["train"].shuffle(seed=42)
test = data["validation"]

model_name = "roberta-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)


def tokenize(batch):
    return tokenizer(batch["sentence"], truncation=True, padding="max_length", max_length=64)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    return {"f1": f1_score(labels, np.argmax(logits, axis=-1))}


test_ds = test.map(tokenize, batched=True)
results = {}
for n in [100, 500, 2000]:
    sub = train.select(range(n)).map(tokenize, batched=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    args = TrainingArguments(output_dir=f"out_{n}", num_train_epochs=5,
                             per_device_train_batch_size=16, learning_rate=2e-5,
                             eval_strategy="no", save_strategy="no",
                             report_to="none", seed=42)
    trainer = Trainer(model=model, args=args, train_dataset=sub,
                      eval_dataset=test_ds, compute_metrics=compute_metrics)
    trainer.train()
    results[n] = round(trainer.evaluate()["eval_f1"], 3)
    print("Examples:", n, "F1:", results[n])
    del model, trainer
    torch.cuda.empty_cache()
print(results)
