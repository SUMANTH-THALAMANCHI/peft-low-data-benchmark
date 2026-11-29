"""Out-of-domain test: models see SST-2 (movie reviews) only; evaluate on SST-2 and on
1,000 Yelp Polarity reviews (restaurants, much longer text, truncated to 600 characters).
  - few-shot Gemma-2-2B-it (5 random example sets of 4 SST-2 examples) on Yelp
  - LoRA (100 and 2000 SST-2 training examples, seeds 1-3) on SST-2 and on Yelp
Needs env var HF_TOKEN (Gemma is a gated model)."""
import gc
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import login
from peft import LoraConfig, get_peft_model
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

try:  # workaround for a torchao/peft version mismatch seen on Kaggle (torchao is not used here)
    import peft.tuners.lora.torchao as _t
    _t.is_torchao_available = lambda: False
except Exception:
    pass

login(token=os.environ["HF_TOKEN"])
data = load_dataset("nyu-mll/glue", "sst2")
train = data["train"].shuffle(seed=42)
test = data["validation"]

yelp = load_dataset("fancyzhx/yelp_polarity", split="test").shuffle(seed=42).select(range(1000))
yelp_texts = [t.replace("\\n", " ").replace("\n", " ").strip()[:600] for t in yelp["text"]]
yelp_labels = list(yelp["label"])

name = "google/gemma-2-2b-it"
tok = AutoTokenizer.from_pretrained(name)
tok.padding_side = "left"
pos_id = tok.encode(" positive", add_special_tokens=False)[0]
neg_id = tok.encode(" negative", add_special_tokens=False)[0]


def load_base():
    return AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, device_map={"": 0})


def prompt0(s):
    return ("Classify the sentiment of the movie review as positive or negative.\n\n"
            "Review: " + s.strip() + "\nSentiment:")


def last_logits(model, prompts):
    inputs = tok(prompts, return_tensors="pt", padding=True).to("cuda:0")
    out = model(**inputs, logits_to_keep=1).logits[:, -1, :]
    return out[:, [neg_id, pos_id]].float()


def eval_set(model, texts, labels, bs=8):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            preds += last_logits(model, [prompt0(s) for s in texts[i:i + bs]]).argmax(-1).tolist()
    return round(f1_score(labels, preds), 3)


# ---- few-shot on Yelp ----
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


def eval_fewshot_on(model, shots, texts, labels, bs=8):
    preds = []
    for i in range(0, len(texts), bs):
        prompts = [build_prompt(shots, s) for s in texts[i:i + bs]]
        inputs = tok(prompts, return_tensors="pt", padding=True).to("cuda:0")
        with torch.no_grad():
            logits = model(**inputs, logits_to_keep=1).logits[:, -1, :]
        preds += (logits[:, pos_id] > logits[:, neg_id]).long().tolist()
    return round(f1_score(labels, preds), 3)


model = load_base()
fs = [eval_fewshot_on(model, make_shots(s), yelp_texts, yelp_labels) for s in [1, 2, 3, 4, 5]]
print("Yelp few-shot mean:", round(float(np.mean(fs)), 3), "std:", round(float(np.std(fs)), 3), fs)
del model
gc.collect()
torch.cuda.empty_cache()


# ---- LoRA trained on SST-2, evaluated on SST-2 and Yelp ----
def run_lora_both(n, seed, r=8, epochs=3, bs=8, lr=2e-4):
    torch.manual_seed(seed)
    model = load_base()
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    sub = train.select(range(n))
    sents, labs = list(sub["sentence"]), list(sub["label"])
    model.train()
    for _ in range(epochs):
        idx = torch.randperm(n).tolist()
        for i in range(0, n, bs):
            b = idx[i:i + bs]
            logits = last_logits(model, [prompt0(sents[j]) for j in b])
            y = torch.tensor([labs[j] for j in b], device="cuda:0")
            F.cross_entropy(logits, y).backward()
            opt.step()
            opt.zero_grad()
    del opt
    gc.collect()
    torch.cuda.empty_cache()
    sst = eval_set(model, list(test["sentence"]), list(test["label"]), bs=16)
    yl = eval_set(model, yelp_texts, yelp_labels)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return sst, yl


for n in [100, 2000]:
    sst_vals, yelp_vals = [], []
    for seed in [1, 2, 3]:
        sst, yl = run_lora_both(n, seed)
        sst_vals.append(sst)
        yelp_vals.append(yl)
        print("LoRA n:", n, "seed:", seed, "SST-2 F1:", sst, "Yelp F1:", yl)
    print("==> LoRA n:", n,
          "SST-2 mean:", round(float(np.mean(sst_vals)), 3), "std:", round(float(np.std(sst_vals)), 3),
          "| Yelp mean:", round(float(np.mean(yelp_vals)), 3), "std:", round(float(np.std(yelp_vals)), 3))
