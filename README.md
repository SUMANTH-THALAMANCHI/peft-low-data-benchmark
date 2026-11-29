# Low-Data Sentiment Classification: Few-shot vs LoRA vs QLoRA vs Full Fine-tuning

How well do different adaptation methods work when only 100 to 2,000 labelled examples are available?
Task: binary sentiment classification on SST-2 (GLUE). Main model: Gemma-2-2B-it. Baselines: TF-IDF + Logistic Regression and RoBERTa-base.

**Extension 1:** few-shot sensitivity to example choice, see [EXTENSION.md](EXTENSION.md)

**Results page:**
https://huggingface.co/spaces/sumanth01/sentiment-results

## Results (F1 on SST-2 validation set, 872 examples)

| Method | 100 | 500 | 2000 |
|---|---|---|---|
| TF-IDF + LR | 0.672 | 0.688 | 0.742 |
| RoBERTa-base, full fine-tuning | 0.675 | 0.896 | 0.909 |
| Gemma-2-2B-it, few-shot (4 examples in prompt, no training) | 0.949 | 0.949 | 0.949 |
| Gemma-2-2B-it, LoRA | 0.945 ± 0.006 (3 seeds) | 0.951 (1 seed) | 0.938 (1 seed) |
| Gemma-2-2B-it, QLoRA (4-bit) | 0.945 ± 0.005 (3 seeds) | 0.929 (1 seed) | 0.937 (1 seed) |

Other few-shot settings: 0 examples = 0.920, 8 examples = 0.949.

### Cost: LoRA vs QLoRA (T4 GPU, seed 42)

| | 100 | 500 | 2000 |
|---|---|---|---|
| LoRA: peak GPU memory / train time | 7.7 GB / 11 s | 7.6 GB / 53 s | 7.8 GB / 211 s |
| QLoRA: peak GPU memory / train time | 3.9 GB / 21 s | 5.1 GB / 106 s | 5.1 GB / 442 s |

## Key findings

1. **Gemma few-shot is already strong** (0.949 with one fixed set of 4 examples; 0.936 ± 0.008 over 5 random example sets, see EXTENSION.md). With 100 training examples, LoRA and QLoRA (0.945 on average over 3 seeds) are only slightly above few-shot: the gap is about one standard deviation.
2. **QLoRA matches LoRA in accuracy at 100 examples** while using about 49% less peak GPU memory (3.9 vs 7.7 GB), at roughly 2x training time.
3. **RoBERTa-base needs more data**: 0.675 at 100 examples, 0.896 at 500. TF-IDF stays far below the transformer models.
4. **Error analysis** (LoRA, 100 examples, seed 42: 43 errors out of 872): errors concentrate on mixed sentiment ("good film, but very glum"), sarcasm, very short or context-dependent lines, and negation. Some labels look debatable.

## Limitations

- Single seed for 500 and 2000 examples; 3 seeds only at 100 examples. Differences of about 0.01 are within noise.
- The test set is the SST-2 validation split (872 examples), because test labels are hidden. Small test set, so confidence intervals are wide.
- Gemma-2B (2B parameters) and RoBERTa-base (125M) differ in size, so this is not a controlled "architecture" comparison.
- Gemma may have seen SST-2 during pretraining (possible contamination).
- Few-shot results use one fixed set of examples and one prompt template.
- Training subsets are the first N examples of a shuffled (seed 42) training set. The 100-example seed experiment varies only training randomness, not the data subset.
- Error categories are from manual reading of the first 30 errors (approximate, subjective).

## Files

- `tfidf_baseline.py`: TF-IDF + Logistic Regression
- `roberta_full_ft.py`: RoBERTa-base full fine-tuning
- `gemma_fewshot.py`: Gemma few-shot prompting (0 / 4 / 8 examples)
- `gemma_lora_qlora.py`: LoRA / QLoRA training; `--seeds` for the 3-seed run, `--errors` for error analysis
- `REPORT.md`: short write-up

## How to run

All experiments were run in a Google Colab notebook on a free T4 GPU (Python 3.13, transformers 5.x). The scripts in this repo were cleaned up from those notebook cells and have not been re-run as standalone scripts. Gemma is a gated model: accept the license on Hugging Face and set a token.

```bash
pip install -r requirements.txt
export HF_TOKEN=your_token_here
python tfidf_baseline.py
python roberta_full_ft.py
python gemma_fewshot.py
python gemma_lora_qlora.py            # LoRA + QLoRA, all sizes
python gemma_lora_qlora.py --seeds    # 3-seed comparison at 100 examples
python gemma_lora_qlora.py --errors   # error analysis
```

Hyperparameters: LoRA r=8, alpha=16, dropout 0.05, targets q/k/v/o projections; 3 epochs, batch size 8, learning rate 2e-4. RoBERTa: 5 epochs, batch size 16, learning rate 2e-5. QLoRA: 4-bit NF4, fp16 compute.

Gemma is used under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
