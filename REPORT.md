# Adapting Language Models in Low-Data Sentiment Classification: Few-shot, LoRA, QLoRA and Full Fine-tuning

**Author:** Sumanth Thalamanchi  |  **Code:** github.com/sumanth-thalamanchi/peft-low-data-benchmark

## 1. Introduction

Labelled data is often scarce. When only a few hundred examples exist, should we fine-tune a model, use a parameter-efficient method, or simply prompt a large pretrained model? We compare five approaches on SST-2 with 100, 500 and 2,000 training examples, and also measure GPU memory and training time.

**Research question:** with very little labelled data, how do few-shot prompting, LoRA, QLoRA and full fine-tuning compare in accuracy and cost?

## 2. Setup

- **Data:** SST-2 (GLUE), binary sentiment. Training subsets of 100, 500, 2,000 examples (first N of a training set shuffled with seed 42). Evaluation on the 872-example validation split, since test labels are hidden. Metric: F1 (positive class).
- **Methods:** (1) TF-IDF (1-2 grams) + Logistic Regression; (2) RoBERTa-base full fine-tuning (5 epochs, lr 2e-5); (3) Gemma-2-2B-it few-shot with 0, 4 or 8 labelled examples in the prompt; (4) Gemma-2-2B-it with LoRA (r=8, alpha=16, q/k/v/o projections, 3 epochs, lr 2e-4); (5) the same with QLoRA (4-bit NF4).
- **Prediction for Gemma:** the model sees a fixed instruction prompt and we compare next-token logits for " positive" and " negative". For LoRA/QLoRA these two logits are trained with cross-entropy.
- **Hardware:** free Colab T4 GPU. Memory is peak allocated GPU memory.

## 3. Results

| Method | 100 | 500 | 2000 |
|---|---|---|---|
| TF-IDF + LR | 0.672 | 0.688 | 0.742 |
| RoBERTa-base full FT | 0.675 | 0.896 | 0.909 |
| Gemma-2-2B few-shot (4 ex.) | 0.949 | 0.949 | 0.949 |
| Gemma-2-2B LoRA | 0.945 ± 0.006 | 0.951* | 0.938* |
| Gemma-2-2B QLoRA | 0.945 ± 0.005 | 0.929* | 0.937* |

Mean ± std over 3 seeds at 100 examples. *Single seed (42). Few-shot: 0 examples 0.920, 8 examples 0.949.

| | LoRA (100 / 500 / 2000) | QLoRA (100 / 500 / 2000) |
|---|---|---|
| Peak GPU memory | 7.7 / 7.6 / 7.8 GB | 3.9 / 5.1 / 5.1 GB |
| Training time | 11 / 53 / 211 s | 21 / 106 / 442 s |

**Observations.**
- Gemma few-shot with 4 examples (0.949) is already close to the best fine-tuned results. At 100 examples LoRA and QLoRA average 0.945, which is not distinguishable from few-shot given a seed standard deviation of about 0.006.
- QLoRA and LoRA reach the same accuracy at 100 examples, but QLoRA uses about half the peak memory (3.9 vs 7.7 GB) and takes about twice as long.
- RoBERTa-base is no better than TF-IDF at 100 examples (0.675 vs 0.672) but improves sharply by 500 examples (0.896).
- Seed 42 gave LoRA 0.952 at 100 examples, while the 3-seed range was 0.939 to 0.954, showing that single-seed comparisons can be misleading.

## 4. Error analysis

For LoRA (100 examples, seed 42) the model makes 43 errors out of 872 (4.9%). Reading the first 30 errors, mistakes are balanced between the two classes and fall mostly into these (approximate, overlapping) groups: mixed sentiment with "but/although" (about 8), sarcasm or backhanded praise (about 6), very short or context-dependent lines such as "cool ?" (about 7), negation (about 4), and cases where the gold label itself looks debatable (about 4).

## 5. Limitations

Single seed at 500 and 2,000 examples; a small evaluation set (872); Gemma-2B and RoBERTa-base differ greatly in size, so the comparison is not controlled; possible pretraining contamination of SST-2 in Gemma; one fixed few-shot prompt and example set; error categories assigned by manual reading. Differences of about 0.01 F1 should not be treated as real.

## 6. Conclusion

In this setting, a strong instruction-tuned LLM prompted with a few examples is a very competitive baseline, and LoRA or QLoRA fine-tuning on 100 examples does not clearly beat it. QLoRA is a good choice when memory is the constraint: same accuracy as LoRA at about half the memory, with roughly 2x training time. Future work: more seeds at all sizes, a size-matched comparison, multiple few-shot prompts, and harder datasets where fine-tuning should help more.
