# Adapting Language Models in Low-Data Sentiment Classification: Few-shot, LoRA, QLoRA and Full Fine-tuning

**Author:** Thalamanchi Sumanth  |  **Code:** github.com/sumanth-thalamanchi/peft-low-data-benchmark

## 1. Introduction

Labelled data is often scarce. When only a few hundred examples exist, should we fine-tune a model, use a parameter-efficient method, or simply prompt a large pretrained model? We compare five approaches on SST-2 with 100, 500 and 2,000 training examples, and also measure GPU memory and training time.

**Research question:** with very little labelled data, how do few-shot prompting, LoRA, QLoRA and full fine-tuning compare in accuracy and cost, and how robust are such comparisons to seeds and example choice?

## 2. Setup

- **Data:** SST-2 (GLUE), binary sentiment. Training subsets of 100, 500, 2,000 examples (first N of a training set shuffled with seed 42). Evaluation on the 872-example validation split, since test labels are hidden. Metric: F1 (positive class).
- **Methods:** (1) TF-IDF (1-2 grams) + Logistic Regression; (2) RoBERTa-base full fine-tuning (5 epochs, lr 2e-5); (3) Gemma-2-2B-it few-shot with 4 labelled examples in the prompt (also 0 and 8); (4) Gemma-2-2B-it with LoRA (r=8, alpha=16, q/k/v/o projections, 3 epochs, lr 2e-4); (5) the same with QLoRA (4-bit NF4).
- **Prediction for Gemma:** a fixed instruction prompt; we compare next-token logits for " positive" and " negative". For LoRA/QLoRA these two logits are trained with cross-entropy.
- **Repeats:** LoRA and QLoRA with 3 seeds (1, 2, 3) at every size; few-shot with 5 random example sets; TF-IDF and RoBERTa with one seed (42).
- **Hardware:** free Colab and Kaggle T4 GPUs.

## 3. Results

| Method | 100 | 500 | 2000 |
|---|---|---|---|
| TF-IDF + LR | 0.672 | 0.688 | 0.742 |
| RoBERTa-base full FT | 0.675 | 0.896 | 0.909 |
| Gemma-2-2B few-shot (4 ex., 5 random sets) | 0.936 ± 0.008 | 0.936 ± 0.008 | 0.936 ± 0.008 |
| Gemma-2-2B LoRA (3 seeds; 2000: 6 runs) | 0.945 ± 0.006 | 0.931 ± 0.015 | 0.949 ± 0.006 |
| Gemma-2-2B QLoRA (3 seeds) | 0.945 ± 0.005 | 0.944 ± 0.013 | 0.945 ± 0.010 |

Mean ± population std. Few-shot uses no training data, so it is one number repeated. The original single fixed example set gave 0.949. The LoRA 2000 cell pools two repeats of seeds 1 to 3 (0.951 ± 0.004 and 0.946 ± 0.007): identical seeds gave results differing by up to 0.007, so std values likely understate run-to-run variation.

Cost (Colab T4, seed 42):

| | LoRA (100 / 500 / 2000) | QLoRA (100 / 500 / 2000) |
|---|---|---|
| Peak GPU memory | 7.7 / 7.6 / 7.8 GB | 3.9 / 5.1 / 5.1 GB |
| Training time | 11 / 53 / 211 s | 21 / 106 / 442 s |

**Observations.**
- LoRA and QLoRA reach the same accuracy within noise at all sizes; QLoRA uses roughly 30 to 50% less peak memory (Colab) and about twice the training time.
- Gemma few-shot (mean 0.936) is a strong baseline. Fine-tuned models are within noise of it at 100 and 500 examples; LoRA at 2,000 examples is slightly higher (0.949 ± 0.006 over 6 runs, about 0.013 above few-shot), which is suggestive but based on few runs.
- The few-shot score depends on which 4 examples are shown (0.927 to 0.946 across sets; 0.949 for the original set).
- Single-seed results were misleading: seed 42 suggested LoRA degrades at 2,000 examples (0.938) and beats QLoRA at 500 (0.951 vs 0.929); with 3 seeds the picture reverses (0.951 at 2,000; QLoRA 0.944 vs LoRA 0.931 at 500).
- RoBERTa-base is no better than TF-IDF at 100 examples (0.675 vs 0.672) but improves sharply by 500 (0.896).

### 3.1 Out-of-domain test (Yelp)

We also evaluated on 1,000 Yelp Polarity reviews (restaurants; about 700 characters on average vs about 100 in SST-2, truncated to 600), with models that only saw SST-2.

| Method | SST-2 F1 | Yelp F1 |
|---|---|---|
| Gemma few-shot (4 ex., 5 sets) | 0.936 ± 0.008 | 0.955 ± 0.003 |
| Gemma LoRA, 100 examples (3 seeds) | 0.945 ± 0.006 | 0.960 ± 0.000 |
| Gemma LoRA, 2000 examples (3 seeds) | 0.946 ± 0.007 | 0.961 ± 0.005 |

Fine-tuning on few SST-2 examples did not reduce performance on the new domain, and all methods are within about 0.006 of each other on Yelp. Higher Yelp scores reflect an easier dataset (longer reviews with clearer sentiment) rather than better robustness. We found no evidence that few-shot prompting is more robust than fine-tuning in this setting.

## 4. Error analysis

For LoRA (100 examples, seed 42) the model makes 43 errors out of 872 (4.9%). Reading the first 30 errors, mistakes are balanced between the two classes and fall mostly into these (approximate, overlapping) groups: mixed sentiment with "but/although" (about 8), sarcasm or backhanded praise (about 6), very short or context-dependent lines such as "cool ?" (about 7), negation (about 4), and cases where the gold label itself looks debatable (about 4).

## 5. Limitations

Few seeds (3) and example sets (5), so std estimates are rough and differences of about 0.01 F1 should not be treated as real; TF-IDF and RoBERTa are single-seed; a small evaluation set (872) and a small out-of-domain set (1,000 Yelp reviews, one domain, prompt still says "movie review"); results not exactly reproducible at 2,000 examples even with fixed seeds; Gemma-2B and RoBERTa-base differ greatly in size, so the comparison is not controlled; possible pretraining contamination of SST-2 in Gemma; one prompt template; few-shot and fine-tuning use different amounts of labelled data; the 500/2000 multi-seed runs were on Kaggle and the rest on Colab; error categories assigned by manual reading.

## 6. Conclusion

In this setting a prompted instruction-tuned LLM is a strong baseline, and LoRA/QLoRA fine-tuning gives at most a small gain (clearest at 2,000 examples), and we saw no loss of robustness on an out-of-domain test. QLoRA matches LoRA in accuracy while using less memory but more time. The main methodological lesson is that single-seed or single-prompt comparisons can reverse once repeated: conclusions drawn from the first runs changed after adding seeds and example sets. Future work: out-of-domain evaluation, more seeds for all methods, a size-matched comparison, and multiple prompt templates.
