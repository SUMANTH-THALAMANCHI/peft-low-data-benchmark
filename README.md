# Low-Data Sentiment Classification: Few-shot vs LoRA vs QLoRA vs Full Fine-tuning

How well do different adaptation methods work when only 100 to 2,000 labelled examples are available?
Task: binary sentiment classification on SST-2 (GLUE). Main model: Gemma-2-2B-it. Baselines: TF-IDF + Logistic Regression and RoBERTa-base.

**Extension 1:** few-shot sensitivity to example choice and 3-seed LoRA/QLoRA runs at all sizes, see [EXTENSION.md](EXTENSION.md)

**Results page:**
https://huggingface.co/spaces/sumanth01/sentiment-results

## Results (F1 on SST-2 validation set, 872 examples)

| Method | 100 | 500 | 2000 |
|---|---|---|---|
| TF-IDF + LR (1 seed) | 0.672 | 0.688 | 0.742 |
| RoBERTa-base, full fine-tuning (1 seed) | 0.675 | 0.896 | 0.909 |
| Gemma-2-2B-it, few-shot, 4 examples (mean ± std over 5 random example sets) | 0.936 ± 0.008 | 0.936 ± 0.008 | 0.936 ± 0.008 |
| Gemma-2-2B-it, LoRA (mean ± std, 3 seeds) | 0.945 ± 0.006 | 0.931 ± 0.015 | 0.951 ± 0.004 |
| Gemma-2-2B-it, QLoRA 4-bit (mean ± std, 3 seeds) | 0.945 ± 0.005 | 0.944 ± 0.013 | 0.945 ± 0.010 |

Few-shot uses no training data, so it is the same number in every column. Its original single run with one fixed example set gave 0.949 (0 examples: 0.920, 8 examples: 0.949). Std is the population standard deviation over only 3 runs (5 for few-shot), so treat it as a rough estimate.

### Single-seed results (seed 42), kept for comparison

| Method | 100 | 500 | 2000 |
|---|---|---|---|
| LoRA | 0.952 | 0.951 | 0.938 |
| QLoRA | 0.948 | 0.929 | 0.937 |

With one seed, LoRA looked like it got worse at 2,000 examples and better than QLoRA at 500. With 3 seeds both impressions disappear.

### Cost: LoRA vs QLoRA (Colab T4 GPU, seed 42)

| | 100 | 500 | 2000 |
|---|---|---|---|
| LoRA: peak GPU memory / train time | 7.7 GB / 11 s | 7.6 GB / 53 s | 7.8 GB / 211 s |
| QLoRA: peak GPU memory / train time | 3.9 GB / 21 s | 5.1 GB / 106 s | 5.1 GB / 442 s |

The 500- and 2000-example multi-seed runs were done on Kaggle, where measured memory and time were higher (e.g. LoRA 12.9 to 14.2 GB, QLoRA 9.2 to 10.4 GB). The cause was not investigated, so memory and time numbers from the two platforms should not be mixed.

## Key findings

1. **Gemma few-shot is strong but depends on which examples are shown.** F1 ranged from 0.927 to 0.946 over 5 random sets of 4 examples (mean 0.936); the original fixed set gave 0.949.
2. **LoRA and QLoRA are indistinguishable in accuracy.** Differences between their means are at most 0.013, comparable to the seed-to-seed std (0.004 to 0.015), at every training size. QLoRA used roughly 30 to 50% less peak GPU memory in the Colab runs, at about 2x training time.
3. **Fine-tuning vs few-shot:** at 100 and 500 examples the fine-tuned models are within noise of few-shot. At 2,000 examples LoRA has the highest mean (0.951 ± 0.004), about 0.015 above the few-shot mean, which is suggestive but based on few runs.
4. **More data did not give a clean trend** for the Gemma models (500 examples had the lowest LoRA mean and the highest variance).
5. **Single-seed comparisons can mislead:** seed 42 alone suggested LoRA degrades at 2,000 examples; 3 seeds show the opposite.
6. **RoBERTa-base needs more data**: 0.675 at 100 examples, 0.896 at 500. TF-IDF stays far below the transformer models.
7. **Error analysis** (LoRA, 100 examples, seed 42: 43 errors out of 872): errors concentrate on mixed sentiment ("good film, but very glum"), sarcasm, very short or context-dependent lines, and negation. Some labels look debatable.

## Limitations

- Only 3 seeds for LoRA/QLoRA and 5 example sets for few-shot; TF-IDF and RoBERTa are single-seed. Differences of about 0.01 F1 are within noise.
- The test set is the SST-2 validation split (872 examples), because test labels are hidden. Small test set, so confidence intervals are wide.
- Gemma-2B (2B parameters) and RoBERTa-base (125M) differ in size, so this is not a controlled "architecture" comparison.
- Gemma may have seen SST-2 during pretraining (possible contamination). One prompt template.
- Training subsets are the first N examples of a shuffled (seed 42) training set. Seeds vary only initialization and batch order, not the data subset.
- The 100-example runs were done on Colab and the 500/2000 multi-seed runs on Kaggle (same code, different environments).
- Error categories are from manual reading of the first 30 errors (approximate, subjective).

## Files

- `tfidf_baseline.py`: TF-IDF + Logistic Regression
- `roberta_full_ft.py`: RoBERTa-base full fine-tuning
- `gemma_fewshot.py`: Gemma few-shot prompting (0 / 4 / 8 examples)
- `gemma_lora_qlora.py`: LoRA / QLoRA training; `--seeds` (with `--n 100|500|2000`) for the 3-seed runs, `--errors` for error analysis
- `fewshot_sensitivity.py`: few-shot with 5 random example sets
- `EXTENSION.md`: extension write-up
- `REPORT.md`: short report

## How to run

All experiments were run in notebooks on free T4 GPUs (Google Colab and Kaggle; Python 3.13, transformers 5.x). The scripts in this repo were cleaned up from those notebook cells and have not been re-run as standalone scripts. Gemma is a gated model: accept the license on Hugging Face and set a token.

```bash
pip install -r requirements.txt
export HF_TOKEN=your_token_here
python tfidf_baseline.py
python roberta_full_ft.py
python gemma_fewshot.py
python fewshot_sensitivity.py
python gemma_lora_qlora.py                    # LoRA + QLoRA, all sizes, seed 42
python gemma_lora_qlora.py --seeds --n 500    # 3 seeds at 500 examples
python gemma_lora_qlora.py --errors           # error analysis
```

Hyperparameters: LoRA r=8, alpha=16, dropout 0.05, targets q/k/v/o projections; 3 epochs, batch size 8, learning rate 2e-4. RoBERTa: 5 epochs, batch size 16, learning rate 2e-5. QLoRA: 4-bit NF4, fp16 compute.

Gemma is used under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
