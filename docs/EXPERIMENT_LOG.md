# Experiment log

Historical results (each repository's own split, 7-queue routing target) and new benchmark results (shared split, 77 intents) are kept apart. Never compare a number from the first table with one from the second.

## A. Historical results, as the original repositories reported them

| Repo | Model | What was measured | Number | Split | File |
|---|---|---|---|---|---|
| A | TF-IDF + LR (`baseline_v1`) | Intent accuracy, 77 + OOS classes | 88.6% | A validation (1,495 Banking77) | `results/train_metrics.json` |
| A | Mean embedding (`neural_v1`) | Intent accuracy | 89.1% | A validation | `results/train_metrics.json` |
| A | TF-IDF + LR | Cost per 1,000 messages (routing) | Rs 2,729 | A validation | `results/val/baseline.json` |
| B | Custom embedding, stopwords kept (unigram, 3 seeds) | Accuracy, 77 classes | 89.8% ± 0.3% | Official test (used for an ablation) | `archive/original_repo_b/results/ablation_negonly.txt` |
| B | TF-IDF + LR | Frozen-test routing cost | Rs 5,283 | B split, frozen test | `archive/original_repo_b/results/test_runs.log` |
| C | TF-IDF word + char + OOF | Intent accuracy | 90.5% | C validation (2,001) | `archive/original_repo_c/results/val/ablations.json` |
| C | EmbeddingBag MLP | Intent accuracy | 88.6% | C validation | `archive/original_repo_c/results/val/neural_ablations.json` |
| C | BiLSTM | Intent accuracy | 89.3% | C validation | same |

## B. 77-class benchmark (this repository)

Shared split: train 8,482, validation 1,495, official test 3,080. Run with `scripts/benchmark_all.py` on 10 Dec 2026, CPU (4 threads), Python 3.13, torch 2.15.0+cpu, scikit-learn 1.10.0.

| Run | Seeds | Outcome | Evidence |
|---|---|---|---|
| 4 classical configurations | deterministic | Word + char TF-IDF best: val 0.901, test 0.909 macro F1 | `results/benchmark/metrics/tfidf_lr_*.json` |
| 7 neural configurations | 42, 43, 44 | Best validation: `emb_keepstop_b` 0.895; best test: `bilstm_c` 0.902 ± 0.009 | `results/benchmark/metrics/*.json` |
| Equivalence check: `meanemb_a` vs `meanemb_own_a` | 42, 43, 44 | Identical macro F1 in every seed: the hand-written layer reproduces `nn.EmbeddingBag` | same |
| Stopword removal (Repo B) | 42, 43, 44 | Removing stopwords costs 0.043 test macro F1 (0.853 vs 0.896) | same |
| Paired bootstrap, 2,000 resamples | n/a | Winner vs BiLSTM: −0.004 [−0.013, +0.005], a tie; vs all others significant | `results/benchmark/significance.json` |

## Differences from the original implementations

- All models are trained on 77 intents. Repositories A and C also trained an out-of-scope class from 100 CLINC150 messages, which belongs to the routing task.
- Repository B ensembled 3 seeds into one model. Here each seed is a separate run and the table reports their spread.
- Repository C's temperature scaling and 7-queue operating point change confidence and routing, not the predicted intent, so they are not part of the benchmark.
- Repository C chose C on validation accuracy. That rule is kept, on the shared validation split.
