# Banking77: An Evidence-Driven NLP Model Competition

**77 Intents. Multiple Architectures. One Evidence-Driven Winner.**

The winner is word + character TF-IDF with logistic regression (`tfidf_lr_wordchar_c`). It scores **0.909 macro F1** on the official Banking77 test set (3,080 messages, 77 intents). It was chosen by the pre-declared rule of the highest validation macro F1. On the test set it beats 9 of the other 10 models by a margin a paired bootstrap says is real. The 10th, the packed BiLSTM (0.902 ± 0.009 over 3 seeds), is a statistical tie. All numbers below come from files in `results/benchmark/`, produced by `scripts/benchmark_all.py`.

> Status: benchmark complete on CPU. The DistilBERT, MiniLM + LR and MLP models in a team notebook (`Build_Week_3_newitr1.ipynb`) are **not** included: the notebook was not in any of the three source repositories.

## 1. Project overview

Four team members built a support-inbox router for a bank on the Banking77 dataset. They worked in three separate repositories, each with its own split, its own metrics and a 7-queue target. This repository turns that work into one fair benchmark of the **original 77-class intent task**:

- one data split for every model;
- the team's real architectures, re-implemented from their original files;
- macro-averaged metrics computed over the whole test set;
- a unified prediction interface.

The original 7-queue router is kept unchanged as a secondary application ([docs/INBOX_ROUTING.md](docs/INBOX_ROUTING.md)). Its numbers are not 77-class results.

## 2. Problem statement

Customers describe the same need in different words, and different needs in similar words: "my card payment was declined" against "my transfer was declined", or "why do I need to verify my identity?" against "I can't verify my identity". A useful classifier must separate **77 closely related intents**, not spot keywords.

Central question: *can different machine-learning architectures reliably distinguish between 77 closely related banking intents, and does a more complex one win?*

## 3. Why banking intent classification matters

The intent decides who handles a message and how fast. A fraud report filed as a card-delivery question waits in the wrong queue. The team's routing application (secondary) shows the cost: the bank's keyword router left 43 of 119 validation fraud messages in a wrong queue ([docs/INBOX_ROUTING.md](docs/INBOX_ROUTING.md)).

## 4. Banking77 dataset

Banking77 (Casanueva et al., 2020, PolyAI, CC BY 4.0) has 13,083 customer messages labelled with 77 intents: 10,003 for training and 3,080 for testing, 40 per intent.

## 5. Dataset statistics and partitions

| Partition | Messages | Source | Used for |
|---|---:|---|---|
| Train | 8,482 | Banking77 train, Repository A's split | Fitting |
| Validation | 1,495 | Banking77 train, held out (about 15% of each intent) | Early stopping, C grid, model selection |
| Test | 3,080 | Official Banking77 test, 40 per intent | Final numbers only |

- **Split:** grouped by normalised text, stratified by intent, seed 42 (`docs/DECISIONS.md` DEC-001 and DEC-002).
- **Leakage:** 26 training texts that also appear in held-out sets were dropped. Overlap between all three partitions is 0, checked at run time (`results/benchmark/benchmark_summary.json`).
- **Test file:** taken from `data/frozen_test.csv`, whose SHA-256 is verified on load.
- **Excluded:** the CLINC150 out-of-scope rows in that file belong to the routing application.

## 6. The 77 intent categories

The labels are the upstream strings, unchanged, in sorted order (stored with every checkpoint as `labels.json`). One of them is `reverted_card_payment?`, with its question mark. The full list, with per-intent F1, is in `results/benchmark/metrics/per_class_f1_top_models.csv`.

## 7. Data preprocessing

Each model keeps its author's preprocessing, because the preprocessing is part of what was being compared.

| Family | Normalisation and tokens |
|---|---|
| Repository A | Client scorer normalisation: lower-case, non-alphanumerics to spaces, whitespace tokens |
| Repository B | Regex tokens; contractions also emit `not`; stopwords kept, or removed in the `dropstop` variant |
| Repository C | Lower-case, curly quotes straightened, apostrophes kept; unigrams + bigrams for bags, unigrams up to 80 tokens for the BiLSTM |

## 8. Experimental methodology

1. Every model is trained on the same 8,482 messages with the same 77 labels.
2. Every choice that the original code made on validation (logistic-regression C, the early-stopping epoch) is made on the shared validation split.
3. Test labels are read only after a model is final.
4. Neural models run with seeds 42, 43 and 44; tables show the mean, with the standard deviation in brackets. The seed-42 run is the saved checkpoint and the source of the confusion matrices.
5. Metrics come from scikit-learn over the full test set, with macro averaging explicit. Nothing is averaged over batches.
6. **Selection rule, fixed before the results:** highest validation macro F1. Test macro F1 is reported, then checked with a paired bootstrap (2,000 resamples) against every rival.

Environment: Python 3.13, PyTorch 2.15 (CPU), scikit-learn 1.10, 4 CPU threads.

## 9. Model architectures

| Model | From | Architecture | Key settings |
|---|---|---|---|
| `tfidf_lr_word_a` | Repo A `src/baseline.py` | TF-IDF word 1–2 grams + logistic regression | C = 10 |
| `tfidf_lr_word_b` | Repo B `src/run_final.py` | Same family, raw text | C = 20 |
| `tfidf_lr_word_c` | Repo C `src/baseline.py` (before) | Same family, class-balanced | C from {2,4,6,8}: 8 |
| `tfidf_lr_wordchar_c` | Repo C `src/baseline.py` (Stage 4) | Word 1–2 + char_wb 3–5 TF-IDF; LR; out-of-fold label-noise down-weighting (121 rows at 0.25) | Class-balanced, C from {4,6,8}: 6 |
| `meanemb_a` | Repo A `src/neural.py` | `nn.EmbeddingBag(mean)` + linear | Dim 64, Adam 0.005 |
| `meanemb_own_a` | Repo A `src/neural_own.py` | Hand-written mean embedding + linear | Same as above |
| `emb_keepstop_b` | Repo B `src/neural.py` | EmbeddingBag(mean) + dropout + linear, negation-aware tokens | Dim 128, Adam 0.003 |
| `emb_dropstop_b` | Repo B | Same, stopwords removed | Same |
| `embbag_linear_c` | Repo C `src/neural.py` | EmbeddingBag(mean) on unigrams + bigrams, linear head | AdamW 0.005, label smoothing 0.05, class weights |
| `embbag_mlp_c` | Repo C | Mean + max pooled bags, LayerNorm + GELU MLP | AdamW 0.003 |
| `bilstm_c` | Repo C | Packed 1-layer BiLSTM (128), mean + max pooling, MLP head | AdamW 0.003 |

All neural models use batch 64. Each keeps the epoch with the lowest validation loss and stops after 5 epochs without improvement. Full hyperparameters for every run are in `results/benchmark/metrics/<model>.json`.

Classical models treat a message as a weighted bag of words and character pieces, and learn one linear boundary per intent. The embedding models learn dense word vectors and average them, so word order is lost. The BiLSTM reads the words in order, in both directions.

## 10. Model comparison (test set, 3,080 messages)

| Model | Family | Val macro F1 | Test macro F1 | Accuracy | Macro P | Macro R | Weighted F1 | Train time (s) | Latency p50 (ms) | Size (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **tfidf_lr_wordchar_c** | Classical | **0.901** | **0.909** | 0.909 | 0.913 | 0.909 | 0.909 | 89.2 | 1.96 | 9.89 |
| emb_keepstop_b | Neural | 0.895 | 0.896 (0.005) | 0.896 | 0.899 | 0.896 | 0.896 | 6.0 | 0.12 | 0.75 |
| bilstm_c | Neural | 0.890 | 0.902 (0.009) | 0.902 | 0.906 | 0.902 | 0.902 | 153.9 | 1.13 | 2.02 |
| meanemb_a | Neural | 0.882 | 0.889 (0.006) | 0.889 | 0.893 | 0.889 | 0.889 | 4.1 | 0.10 | 0.59 |
| meanemb_own_a | Neural | 0.882 | 0.889 (0.006) | 0.889 | 0.893 | 0.889 | 0.889 | 4.0 | 0.13 | 0.59 |
| tfidf_lr_word_c | Classical | 0.882 | 0.893 | 0.893 | 0.897 | 0.893 | 0.893 | 27.6 | 0.44 | 5.19 |
| embbag_mlp_c | Neural | 0.880 | 0.894 (0.002) | 0.894 | 0.897 | 0.894 | 0.894 | 31.2 | 0.17 | 6.68 |
| tfidf_lr_word_b | Classical | 0.878 | 0.889 | 0.889 | 0.894 | 0.889 | 0.889 | 19.9 | 0.46 | 11.77 |
| embbag_linear_c | Neural | 0.877 | 0.892 (0.004) | 0.892 | 0.897 | 0.892 | 0.892 | 5.7 | 0.08 | 3.35 |
| tfidf_lr_word_a | Classical | 0.877 | 0.890 | 0.889 | 0.895 | 0.889 | 0.890 | 18.8 | 0.65 | 11.77 |
| emb_dropstop_b | Neural | 0.847 | 0.853 (0.003) | 0.853 | 0.859 | 0.853 | 0.853 | 3.7 | 0.06 | 0.65 |

Sorted by validation macro F1, the selection metric. Source: `results/benchmark/model_comparison.csv`. Latency is one message at a time, median of 1,000 calls. Size is the checkpoint folder on disk.

## 11. Performance visualisations

| Figure | Shows |
|---|---|
| ![](results/benchmark/figures/macro_f1_comparison.png) | Test macro F1, neural mean ± 1 SD |
| ![](results/benchmark/figures/per_class_f1.png) | Per-intent F1: winner against the BiLSTM |
| ![](results/benchmark/figures/training_curves.png) | Neural train and validation loss, kept epoch marked |

Also in `results/benchmark/figures/`: accuracy, training time, latency, model size, generalisation gap, and full and row-normalised 77×77 confusion matrices for the winner, the BiLSTM and the best validation neural model.

## 12. Macro F1 analysis

Macro F1 gives each of the 77 intents equal weight; weighted F1 weights by support. On this test set, with exactly 40 messages per intent, the two are nearly identical, and so are accuracy and macro recall. The deciding information is per-intent F1 and the spread across seeds.

The paired bootstrap of the winner against each rival is in `results/benchmark/significance.json`. Every difference is significant except against `bilstm_c`:

| Rival | Winner minus rival, macro F1 | 95% interval |
|---|---:|---|
| bilstm_c (seed 42) | −0.004 | −0.013 to +0.005, **not significant** |
| emb_keepstop_b | +0.019 | +0.010 to +0.028 |
| tfidf_lr_word_c (same model without character n-grams) | +0.016 | +0.009 to +0.023 |
| emb_dropstop_b | +0.053 | +0.043 to +0.065 |

## 13. Confusion matrix analysis

The hardest intents for the winner are:

| Intent | Test F1 |
|---|---:|
| `balance_not_updated_after_bank_transfer` | 0.71 |
| `top_up_failed` | 0.77 |
| `pending_transfer` | 0.80 |
| `why_verify_identity` | 0.80 |

The most frequent confusions are between near-synonymous intents:

- `pending_top_up` → `top_up_failed` (5)
- `why_verify_identity` ↔ `verify_my_identity` ↔ `unable_to_verify_identity` (4 each way)
- `card_arrival` → `card_delivery_estimate` (4)
- `fiat_currency_support` → `supported_cards_and_currencies` (4)

These pairs differ by intent, not vocabulary. Repository C's out-of-fold audit flagged about 10% intent disagreement in the training labels. Some of these errors are therefore label ambiguity, not model failure (see Ying & Thomas, 2022).

## 14. Generalisation

Generalisation gap is train macro F1 minus test macro F1. The winner has the smallest gap (0.080), then the BiLSTM (0.085). The word-only TF-IDF models, which fit training data almost perfectly (0.997–0.999), have gaps of 0.104–0.111.

## 15. Computational efficiency

| Model | Training | Latency | Size | Test macro F1 |
|---|---|---|---|---:|
| `emb_keepstop_b` | 6 s | 0.12 ms | 0.75 MB | 0.896 |
| `tfidf_lr_wordchar_c` | 89 s | 1.96 ms | 9.9 MB | 0.909 |
| `bilstm_c` | 154 s | 1.13 ms | 2.0 MB | 0.902 |

Every model answers one message in under 2 ms on CPU, so latency is not a constraint for any of them.

## 16. Winning model

`tfidf_lr_wordchar_c`, from Repository C's Stage 4 baseline. Checkpoint: `artifacts/checkpoints/tfidf_lr_wordchar_c` (pointer in `artifacts/best_model.json`).

| Category | Model | Basis |
|---|---|---|
| Overall winner | `tfidf_lr_wordchar_c` | Highest validation macro F1 (0.901); test 0.909 |
| Runner-up | `bilstm_c` on test (statistical tie), `emb_keepstop_b` on validation | Bootstrap; validation macro F1 |
| Best classical | `tfidf_lr_wordchar_c` | |
| Best neural | `emb_keepstop_b` by the selection rule (validation); `bilstm_c` by test macro F1 | |
| Most efficient | `emb_keepstop_b` | 0.896 test macro F1 at 6 s training, 0.12 ms, 0.75 MB |
| Strongest class-wise balance | `bilstm_c` (seed 42) | Lowest per-intent F1 0.78 vs 0.71 for the winner; both have 2 intents below 0.80 and the same spread (SD 0.054) |

## 17. Why the winner was selected

- It has the highest validation macro F1, the rule fixed in advance.
- On the test set it is significantly better than 9 of 10 rivals.
- It is deterministic, with no seed variance. The BiLSTM ranges from 0.896 to 0.913 across 3 seeds.
- It has the smallest generalisation gap.

A more complex architecture did not win outright. The BiLSTM matches it statistically, at nearly twice the training time and with seed-dependent results. Character n-grams, not depth, gave the clearest single gain: +0.016 macro F1 over the same model without them.

## 18. Model limitations

- Scores are uncalibrated probabilities (`"calibrated": false` in every prediction).
- Training data is UK/EU banking English. Words such as UPI, KYC and rupee never appear (see [docs/INBOX_ROUTING.md](docs/INBOX_ROUTING.md)).
- Out-of-scope messages are not modelled here. The classifier always returns one of the 77 intents unless the input is empty or has no known word.
- The benchmark is a single split. Neural results average 3 seeds; classical results are one deterministic fit.
- The models in the missing notebook (DistilBERT, MiniLM) were not evaluated. A transformer would be the natural next comparison.

## 19. Prediction pipeline

```python
import sys; sys.path.insert(0, "src")        # or: pip install -e .
from banking77 import Banking77Classifier

clf = Banking77Classifier.load("artifacts/checkpoints/tfidf_lr_wordchar_c")
clf.predict("I want to transfer money to another bank account")
```

The output below is real, from the winning checkpoint:

```json
{"intent": "transfer_into_account", "confidence": 0.9911,
 "top_predictions": [{"intent": "transfer_into_account", "confidence": 0.9911},
                     {"intent": "beneficiary_not_allowed", "confidence": 0.0033},
                     {"intent": "balance_not_updated_after_bank_transfer", "confidence": 0.0016}],
 "calibrated": false, "status": "ok", "model": "tfidf_lr_wordchar_c"}
```

- Empty input returns `"status": "empty_input"`, and a message with no known word returns `"no_known_words"`. Neither carries an intent.
- A non-string input raises `TypeError`.
- `predict_batch(texts, top_k)` handles lists.
- Command line: `python scripts/predict.py "my card was stolen yesterday"`.

## 20. Installation

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build; use the CUDA index for GPU
python -m pip install -r requirements.txt
```

Tested with Python 3.13, torch 2.15.0+cpu, scikit-learn 1.10.0, numpy 2.5, pandas 3.1, matplotlib 3.11.

## 21. Reproduction

```bash
python scripts/benchmark_all.py      # trains all 11 models (about 20 minutes on 4 CPU threads), writes results/benchmark/
python scripts/significance.py       # paired bootstrap against the top model
python scripts/make_figures.py       # all figures from the saved results
python -m pytest -q                  # 52 tests: the 30 original routing tests + 22 benchmark tests
```

Checkpoints (54 MB in total) are regenerated by the benchmark and are not committed.

## 22. Project architecture

```
src/banking77/         77-class benchmark package
  data.py              the one split, label order, leakage check
  evaluation.py        macro / weighted / per-class metrics, confusion matrices
  models/classical.py  the four TF-IDF + LR configurations
  models/neural.py     the seven neural configurations and one training loop
  classifier.py        Banking77Classifier: load, predict, predict_batch
scripts/               benchmark_all.py, significance.py, make_figures.py, predict.py
tests/test_banking77.py
results/benchmark/     metrics, predictions, reports, confusion matrices, figures
archive/               Repositories B and C exactly as received (see archive/README.md)
src/*.py, client/, models/, results/{val,field,train}/   original Repository A routing application
docs/                  INBOX_ROUTING.md (original README), DATA_AUDIT, DECISIONS, MODEL_COMPARISON, EXPERIMENT_LOG, CONTRIBUTIONS
```

## 23. Four team roles

| Role | Owns |
|---|---|
| NLP data and evaluation engineer | `src/banking77/data.py`, `evaluation.py`, the split, the data audit |
| Classical ML engineer | `models/classical.py`, the TF-IDF experiments, character n-grams and label-noise weighting |
| Deep learning engineer | `models/neural.py`, the training loop, the seed study, the training curves |
| MLOps and integration engineer | `classifier.py`, `scripts/`, tests, figures, this README |

These are proposed roles. Who did what historically is recorded only where Git or the documents show it (`docs/CONTRIBUTIONS.md`).

## 24. Contributors

See `docs/CONTRIBUTIONS.md`. Names and handles are placeholders until the team confirms them.

## 25. Future improvements

- Recover and evaluate the transformer notebook.
- Add a cross-validated estimate over several splits.
- Calibrate scores on validation and report reliability.
- Ensemble the TF-IDF winner with the BiLSTM.
- Add Indian-banking test messages.

## 26. References

- Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders", NLP4ConvAI. Banking77, CC BY 4.0, https://github.com/PolyAI-LDN/task-specific-datasets
- Larson et al. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP. CLINC150, CC BY 3.0.
- Ying & Thomas (2022), "Label Errors in BANKING77", Workshop on Insights from Negative Results in NLP.

> "Our objective was not to build the most complicated model. It was to understand the problem, investigate competing architectures, evaluate them fairly and select the strongest solution through reproducible experimental evidence."
