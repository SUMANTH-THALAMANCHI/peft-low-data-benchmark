"""Few-shot sensitivity: how much does the Gemma-2-2B-it few-shot F1 on SST-2 change
with the choice of the 4 in-context examples? (5 random example sets)
Needs env var HF_TOKEN (Gemma is a gated model)."""
import os
import random

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import login
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

login(token=os.environ["HF_TOKEN"])

data = load_dataset("nyu-mll/glue", "sst2")
train = data["train"].shuffle(seed=42)
test = data["validation"]

name = "google/gemma-2-2b-it"
tok = AutoTokenizer.from_pretrained(name)
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map={"": 0})

pos_id = tok.encode(" positive", add_special_tokens=False)[0]
neg_id = tok.encode(" negative", add_special_tokens=False)[0]

pool = list(train.select(range(2000)))
pos_pool = [x for x in pool if x["label"] == 1]
neg_pool = [x for x in pool if x["label"] == 0]


def make_shots(seed, k=4):
    rng = random.Random(seed)
    shots = rng.sample(pos_pool, k // 2) + rng.sample(neg_pool, k // 2)
    rng.shuffle(shots)
    return shots


def build_prompt(shots, sentence):
    text = "Classify the sentiment of each movie review as positive or negative.\n\n"
    for s in shots:
        label = "positive" if s["label"] == 1 else "negative"
        text += "Review: " + s["sentence"].strip() + "\nSentiment: " + label + "\n\n"
    return text + "Review: " + sentence.strip() + "\nSentiment:"


def eval_fewshot(shots, bs=8):
    sentences, labels, preds = list(test["sentence"]), list(test["label"]), []
    for i in range(0, len(sentences), bs):
        prompts = [build_prompt(shots, s) for s in sentences[i:i + bs]]
        inputs = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            logits = model(**inputs, logits_to_keep=1).logits[:, -1, :]
        preds += (logits[:, pos_id] > logits[:, neg_id]).long().tolist()
    return round(f1_score(labels, preds), 3)


scores = []
for seed in [1, 2, 3, 4, 5]:
    f1 = eval_fewshot(make_shots(seed))
    scores.append(f1)
    print("example-set seed", seed, "F1:", f1)
print("mean:", round(float(np.mean(scores)), 3), "std:", round(float(np.std(scores)), 3), scores)
