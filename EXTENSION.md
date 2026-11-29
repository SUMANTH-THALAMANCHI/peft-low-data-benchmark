# Extension 1: How sensitive is few-shot performance to the choice of examples?

In the main experiment, Gemma-2-2B-it few-shot (4 examples) reached F1 = 0.949 on SST-2, which looked as good as LoRA/QLoRA trained on 100 examples. That number came from a single, fixed set of 4 examples. This extension checks whether it was representative.

## Setup

- Same model, prompt template, test set (SST-2 validation, 872 examples) and metric (F1) as the main experiment.
- 5 different sets of 4 examples (2 positive, 2 negative), sampled at random with seeds 1 to 5 from the first 2,000 examples of the shuffled training set.
- Code: `fewshot_sensitivity.py`. Run on a free Kaggle T4 GPU.

## Results

| Example set (seed) | 1 | 2 | 3 | 4 | 5 | Mean ± std |
|---|---|---|---|---|---|---|
| Few-shot F1 (4 examples) | 0.946 | 0.944 | 0.931 | 0.932 | 0.927 | 0.936 ± 0.008 |

For comparison (from the main experiment, 100 training examples, 3 seeds): LoRA 0.945 ± 0.006, QLoRA 0.945 ± 0.005. The original fixed-set few-shot result was 0.949.

## What changed in the conclusions

- Few-shot F1 varies from 0.927 to 0.946 depending only on which 4 examples are shown. The original 0.949 was at the high end of this range.
- On average, LoRA and QLoRA at 100 examples (0.945) are slightly above few-shot (0.936), by about one standard deviation. The earlier statement that fine-tuning "does not beat" few-shot should therefore be read as: *the difference is small, and few-shot results depend noticeably on example choice*.
- Takeaway: comparing methods using a single prompt configuration can give a misleading picture.

## Caveats

- 5 example sets for few-shot and 3 seeds for LoRA/QLoRA: the difference of about 0.009 is suggestive, not conclusive.
- The few-shot examples here are drawn randomly from the first 2,000 training examples; the main experiment used a fixed selection from the first 200. The two setups are not identical.
- The LoRA/QLoRA models see 100 labelled examples in training, while few-shot uses 4 in the prompt, so they use different amounts of labelled data.
- Same model, same prompt template, one dataset.

## Planned next (not done yet)

- More seeds for LoRA/QLoRA at 500 and 2,000 examples.
- Out-of-domain evaluation (train on SST-2, test on a different domain) to compare robustness of few-shot and fine-tuned models.
