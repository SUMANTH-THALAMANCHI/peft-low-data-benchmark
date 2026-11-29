# Extension 1: Robustness of the comparison (few-shot example choice, more seeds)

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
| LoRA | 0.945 ± 0.006 | 0.931 ± 0.015 | 0.951 ± 0.004 |
| QLoRA | 0.945 ± 0.005 | 0.944 ± 0.013 | 0.945 ± 0.010 |

Per-seed F1 (seeds 1, 2, 3):
- 500 examples: LoRA 0.910, 0.946, 0.938; QLoRA 0.956, 0.951, 0.926
- 2,000 examples: LoRA 0.947, 0.957, 0.949; QLoRA 0.933, 0.944, 0.958

## What changed in the conclusions

1. **Few-shot:** the original 0.949 was a good example set; across random sets the mean is 0.936 ± 0.008.
2. **LoRA vs QLoRA:** no consistent accuracy difference at any size. The single-seed run suggested LoRA > QLoRA at 500 examples (0.951 vs 0.929); with 3 seeds the order reverses (0.931 vs 0.944) and the gap is within the std.
3. **LoRA at 2,000 examples:** single seed suggested a drop (0.938); with 3 seeds it has the highest mean of all methods (0.951 ± 0.004), about 0.015 above the few-shot mean. This is suggestive, not conclusive (3 runs vs 5 example sets).
4. **Variance:** seed-to-seed std is largest at 500 examples (0.013 to 0.015). One LoRA seed gave 0.910.

## Caveats

- 3 seeds and 5 example sets are small samples; std values are rough (population std).
- Few-shot uses 4 labelled examples in the prompt; LoRA/QLoRA train on N labelled examples. They use different amounts of labelled data.
- Colab and Kaggle runs may differ slightly in library versions. Memory and time measured on Kaggle (LoRA 12.9 to 14.2 GB, QLoRA 9.2 to 10.4 GB) were higher than on Colab; the reason was not investigated, so cost numbers are only comparable within one platform.
- One model, one prompt template, one dataset.

## Planned next (not done yet)

- Out-of-domain evaluation (train on SST-2, test on a different domain) to compare the robustness of few-shot and fine-tuned models.
- Multi-seed runs for RoBERTa and TF-IDF baselines.
