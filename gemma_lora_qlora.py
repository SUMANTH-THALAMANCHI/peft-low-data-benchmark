"""LoRA and QLoRA (4-bit) fine-tuning of gemma-2-2b-it on SST-2.
Classification = compare logits of " negative" / " positive" at the last position.

Usage:
  python gemma_lora_qlora.py              # LoRA + QLoRA, sizes 100/500/2000, seed 42
  python gemma_lora_qlora.py --seeds      # 3 seeds (1,2,3), mean +- std; use --n 500 or --n 2000 for other sizes
  python gemma_lora_qlora.py --errors     # print wrong predictions of LoRA (100 ex., seed 42)
Needs env var HF_TOKEN (Gemma is a gated model)."""
import argparse, gc, os, time
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import login
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

login(token=os.environ["HF_TOKEN"])
data = load_dataset("nyu-mll/glue", "sst2")
train = data["train"].shuffle(seed=42)
test = data["validation"]

name = "google/gemma-2-2b-it"
tok = AutoTokenizer.from_pretrained(name)
tok.padding_side = "left"
pos_id = tok.encode(" positive", add_special_tokens=False)[0]
neg_id = tok.encode(" negative", add_special_tokens=False)[0]


def load_base(quant=False):
    kwargs = dict(device_map="auto")
    if quant:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    else:
        kwargs["dtype"] = torch.float16
    return AutoModelForCausalLM.from_pretrained(name, **kwargs)


def prompt0(s):
    return ("Classify the sentiment of the movie review as positive or negative.\n\n"
            "Review: " + s.strip() + "\nSentiment:")


def last_logits(model, prompts):
    inputs = tok(prompts, return_tensors="pt", padding=True).to("cuda")
    out = model(**inputs, logits_to_keep=1).logits[:, -1, :]
    return out[:, [neg_id, pos_id]].float()


def run_lora(n, quant=False, r=8, epochs=3, bs=8, lr=2e-4, seed=42, return_wrong=False):
    torch.manual_seed(seed)
    model = load_base(quant)
    if quant:
        model = prepare_model_for_kbit_training(model)
    cfg = LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=0.05,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    sub = train.select(range(n))
    sents, labs = list(sub["sentence"]), list(sub["label"])

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model.train()
    for _ in range(epochs):
        idx = torch.randperm(n).tolist()
        for i in range(0, n, bs):
            b = idx[i:i + bs]
            logits = last_logits(model, [prompt0(sents[j]) for j in b])
            y = torch.tensor([labs[j] for j in b], device="cuda")
            F.cross_entropy(logits, y).backward()
            opt.step()
            opt.zero_grad()
    train_time = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9

    model.eval()
    ts, tl, preds = list(test["sentence"]), list(test["label"]), []
    with torch.no_grad():
        for i in range(0, len(ts), 16):
            preds += last_logits(model, [prompt0(s) for s in ts[i:i + 16]]).argmax(-1).tolist()
    f1 = round(f1_score(tl, preds), 3)
    wrong = [(ts[i].strip(), tl[i], preds[i]) for i in range(len(ts)) if preds[i] != tl[i]]
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    if return_wrong:
        return wrong
    return f1, round(train_time), round(peak, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", action="store_true")
    ap.add_argument("--errors", action="store_true")
    ap.add_argument("--n", type=int, default=100, help="training size for --seeds")
    args = ap.parse_args()

    if args.errors:
        wrong = run_lora(100, return_wrong=True)
        print("Total wrong:", len(wrong), "of", len(test))
        for s, t, p in wrong[:30]:
            print("TRUE:", t, "PRED:", p, "|", s)
    elif args.seeds:
        res = {"LoRA": [], "QLoRA": []}
        for seed in [1, 2, 3]:
            res["LoRA"].append(run_lora(args.n, quant=False, seed=seed)[0])
            res["QLoRA"].append(run_lora(args.n, quant=True, seed=seed)[0])
        for k, v in res.items():
            print(k, "mean:", round(float(np.mean(v)), 3), "std:", round(float(np.std(v)), 3), v)
    else:
        for quant in [False, True]:
            for n in [100, 500, 2000]:
                f1, secs, gb = run_lora(n, quant=quant)
                print("QLoRA" if quant else "LoRA", "n:", n, "F1:", f1, "time(s):", secs, "GPU(GB):", gb)
