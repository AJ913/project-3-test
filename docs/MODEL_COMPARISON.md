# Model comparison

The full table, figures and selection are in the main [README](../README.md), sections 10 to 17. The machine-readable sources are:

| File | Contents |
|---|---|
| `results/benchmark/model_comparison.csv` | One row per model: all metrics, time, latency, size, gap |
| `results/benchmark/benchmark_summary.json` | The same rows plus environment, partitions and leakage check |
| `results/benchmark/metrics/<model>.json` | Every run (seed), hyperparameters, chosen epoch or C, latency, top confusions |
| `results/benchmark/reports/<model>_classification_report.json` | Per-intent precision, recall and F1 |
| `results/benchmark/confusion_matrices/<model>.csv` | 77×77 counts |
| `results/benchmark/predictions/<model>_test.csv` | Every test prediction with top-3 intents, for error analysis |
| `results/benchmark/significance.json` | Paired bootstrap of the winner against each model |

## Selection, in the order the rule applies

1. Validation macro F1 (fixed in advance): `tfidf_lr_wordchar_c` 0.901, then `emb_keepstop_b` 0.895 and `bilstm_c` 0.890.
2. Macro precision and recall on test: winner 0.913 / 0.909; BiLSTM 0.906 / 0.902.
3. Per-intent results: both have 2 intents below 0.80 F1. The winner's weakest is `balance_not_updated_after_bank_transfer` (0.71); the BiLSTM's weakest is 0.78.
4. Generalisation gap: winner 0.080, the smallest of all 11 models.
5. Cost: winner 89 s to train, 2.0 ms a message, 9.9 MB; BiLSTM 154 s, 1.1 ms, 2.0 MB.
6. Reproducibility: the winner is deterministic; the BiLSTM varies from 0.896 to 0.913 across seeds.

Verdict: `tfidf_lr_wordchar_c`. On the test set alone, it and `bilstm_c` are a practical tie.
