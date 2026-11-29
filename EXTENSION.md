# Extension 1: Robustness of the comparison (few-shot example choice, more seeds, out-of-domain test)

The main experiment compared methods using one few-shot example set and, for LoRA/QLoRA, a single seed at 500 and 2,000 examples. This extension checks whether the conclusions hold up.

## Part A: Sensitivity of few-shot to the choice of examples

- Same model (Gemma-2-2B-it), prompt template, test set (SST-2 validation, 872 examples) and metric (F1) as the main experiment.
- 5 different sets of 4 examples (2 positive, 2 negative), sampled at random with seeds 1 to 5 from the first 2,000 examples of the shuffled training set.
- Code: `fewshot_sensitivity.py`. Run on a free Kaggle T4 GPU.

| Example set (seed) | 1 | 2 | 3 | 4 | 5 | Mean ± std |
|---|---|---|---|---|---|---|
| Few-shot F1 (4 examples) | 0.946 | 0.944 | 0.931 | 0.932 | 0.927 | 0.936 ± 0.008 |

The original fixed-set result (0.949) was at the high end of this range. Showing different examples changes F1 by up to about 0.02.

## Part B: LoRA and QLoRA with 3 seeds at every size

- Seeds 1, 2, 3; same hyperparameters as the main experiment (r=8, 3 epochs, lr 2e-4, batch size 8). The training subset (first N examples) is fixed; seeds change LoRA initialization and batch order.
- 100 examples: run on Colab. 500 and 2,000 examples: run on Kaggle T4 (`python gemma_lora_qlora.py --seeds --n 500`).

| Method | 100 | 500 | 2000 |
|---|---|---|---|
| LoRA | 0.945 ± 0.006 | 0.931 ± 0.015 | 0.951 ± 0.004 (first run); 0.946 ± 0.007 (repeat, see Part C) |
| QLoRA | 0.945 ± 0.005 | 0.944 ± 0.013 | 0.945 ± 0.010 |

Per-seed F1 (seeds 1, 2, 3):
- 500 examples: LoRA 0.910, 0.946, 0.938; QLoRA 0.956, 0.951, 0.926
- 2,000 examples: LoRA 0.947, 0.957, 0.949; QLoRA 0.933, 0.944, 0.958

## What changed in the conclusions

1. **Few-shot:** the original 0.949 was a good example set; across random sets the mean is 0.936 ± 0.008.
2. **LoRA vs QLoRA:** no consistent accuracy difference at any size. The single-seed run suggested LoRA > QLoRA at 500 examples (0.951 vs 0.929); with 3 seeds the order reverses (0.931 vs 0.944) and the gap is within the std.
3. **LoRA at 2,000 examples:** single seed suggested a drop (0.938); with 3 seeds the first run gave 0.951 ± 0.004, but a repeat of the same seeds gave 0.946 ± 0.007 (see Part C). Pooling both (6 runs): 0.949 ± 0.006, about 0.013 above the few-shot mean (0.936). This is suggestive, not conclusive.
4. **Variance:** seed-to-seed std is largest at 500 examples (0.013 to 0.015). One LoRA seed gave 0.910.

## Caveats

- 3 seeds and 5 example sets are small samples; std values are rough (population std).
- Few-shot uses 4 labelled examples in the prompt; LoRA/QLoRA train on N labelled examples. They use different amounts of labelled data.
- Colab and Kaggle runs may differ slightly in library versions. Memory and time measured on Kaggle (LoRA 12.9 to 14.2 GB, QLoRA 9.2 to 10.4 GB) were higher than on Colab; the reason was not investigated, so cost numbers are only comparable within one platform.
- One model, one prompt template, one dataset.

## Part C: out-of-domain evaluation (train on SST-2, test on Yelp)

- Models only ever see SST-2 (movie reviews). They are additionally evaluated on 1,000 random reviews from the Yelp Polarity test split (restaurants; about 700 characters on average vs about 100 for SST-2; truncated to 600 characters). The same "movie review" prompt is used for all methods.
- Few-shot: the same 5 random example sets as in Part A. LoRA: 100 and 2,000 training examples, seeds 1 to 3, evaluated on both SST-2 and Yelp (`domain_shift_yelp.py`, run on Kaggle T4).

| Method | SST-2 F1 | Yelp F1 |
|---|---|---|
| Few-shot, 4 examples (5 sets) | 0.936 ± 0.008 | 0.955 ± 0.003 |
| LoRA, 100 examples (3 seeds) | 0.945 ± 0.006 | 0.960 ± 0.000 |
| LoRA, 2000 examples (3 seeds) | 0.946 ± 0.007 | 0.961 ± 0.005 |

Per-seed values: LoRA-100: SST-2 0.954, 0.943, 0.939; Yelp 0.960, 0.960, 0.960. LoRA-2000: SST-2 0.940, 0.956, 0.943; Yelp 0.955, 0.968, 0.959. Few-shot on Yelp: 0.955, 0.960, 0.953, 0.952, 0.955.

**Findings.**
- Fine-tuning on a small amount of SST-2 data did not reduce performance on Yelp: all three methods are within about 0.006 of each other, which is within noise. We found no evidence that few-shot is more robust than fine-tuning here.
- All methods score higher on Yelp than on SST-2. Yelp reviews are longer and have clearer sentiment, so this reflects an easier dataset, not better "robustness"; scores should be compared across methods, not across datasets.
- **Reproducibility note:** the LoRA-2000 SST-2 scores in this repeat (0.940, 0.956, 0.943) differ from the first run with the same seeds (0.947, 0.957, 0.949), by up to 0.007. The 100-example runs were identical in both runs. So seeds do not fully control run-to-run variation at 2,000 examples (GPU non-determinism), and the std values reported for 3 runs likely understate it.

**Caveats.** Only one other domain; 1,000 Yelp test reviews (standard error about 0.006); the prompt says "movie review" even for Yelp; reviews truncated to 600 characters; one model.

## Planned next (not done yet)

- Multi-seed runs for the RoBERTa and TF-IDF baselines (currently single-seed).
- A second dataset or model to check whether the findings generalize.
