"""Few-shot prompting of gemma-2-2b-it on SST-2 (0 / 4 / 8 examples in the prompt).
Prediction = compare next-token logits of " positive" vs " negative".
Needs a Hugging Face token (env var HF_TOKEN) with access to the gated Gemma model."""
import os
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
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map="auto")
pos_id = tok.encode(" positive", add_special_tokens=False)[0]
neg_id = tok.encode(" negative", add_special_tokens=False)[0]


def make_shots(k):
    pool = list(train.select(range(200)))
    pos = [x for x in pool if x["label"] == 1][: k // 2]
    neg = [x for x in pool if x["label"] == 0][: k // 2]
    shots = []
    for p, n in zip(pos, neg):
        shots += [p, n]
    return shots


def build_prompt(shots, sentence):
    text = "Classify the sentiment of each movie review as positive or negative.\n\n"
    for s in shots:
        label = "positive" if s["label"] == 1 else "negative"
        text += f"Review: {s['sentence'].strip()}\nSentiment: {label}\n\n"
    return text + f"Review: {sentence.strip()}\nSentiment:"


def eval_fewshot(k, bs=8):
    shots = make_shots(k)
    sentences, labels, preds = list(test["sentence"]), list(test["label"]), []
    for i in range(0, len(sentences), bs):
        prompts = [build_prompt(shots, s) for s in sentences[i:i + bs]]
        inputs = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            logits = model(**inputs, logits_to_keep=1).logits[:, -1, :]
        preds += (logits[:, pos_id] > logits[:, neg_id]).long().tolist()
    return round(f1_score(labels, preds), 3)


for k in [0, 4, 8]:
    print("Examples in prompt:", k, "F1:", eval_fewshot(k))
