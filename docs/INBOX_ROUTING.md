> **Secondary application.** This is the original README of the 7-queue support-inbox router (Repository A, unchanged except that image links now point one folder up). Its numbers are queue-routing results on Repository A's validation split, **not** 77-class intent-classification results. The 77-class benchmark is in the main [README](../README.md).

# InboxGuard: support inbox triage for an Indian digital bank

InboxGuard reads every message that reaches the bank's support inbox and either routes it to one of seven queues or hands it to a person, with a confidence. On validation, the TF-IDF baseline auto-routes 80.8% of messages, leaves no fraud message in a wrong queue, and costs Rs 2,729 per 1,000 messages, against Rs 12,000 when a person reads every message and Rs 63,877 for the bank's current keyword router (`results/val/*.json`).

Build 3, Cohort 2, IIT Gandhinagar PG Diploma in AI-ML and Agentic AI Engineering. The client and every business figure are invented for teaching. Freshworks and Freshdesk are named to make the scenario concrete; Freshworks did not supply this project or its data.

## Status

| Stage | Gate | State |
|---|---|---|
| 1 Frame | Mon 7 Dec | Done (committed Tue 8 Dec): PRD, data audit, leak-free split, keyword router scored |
| 2 Baseline | Tue 8 Dec | Done: baseline scored, operating point chosen (DEC-004), trade-off chart, error sheet started |
| 3 Neural | Wed 9 Dec | Model, loss log and curve, stopping rule, neural operating point, comparison and field sample A done; field sample B and the main video still to do |
| 4 Freeze | Thu 10 Dec | To do |

## Results on validation (not the verdict)

Validation is `data/splits/val.csv`: 1,495 Banking77 messages and 100 out-of-scope messages, 119 of them fraud. The client's limits are scaled to this size by `client/accept.py`. Numbers copied from the JSON files named in the last column.

| System | Fraud missed (of 119), limit 1 | Out-of-scope auto-routed (of 100), limit 10 | Misroutes among auto-routed, limit 3% | Auto-routed, at least 70% | Cost per 1,000, below Rs 12,000 | File |
|---|---|---|---|---|---|---|
| Keyword router (the client's) | 43 FAIL | 2 PASS | 23.0% FAIL | 73.2% PASS | Rs 63,877 FAIL | `results/val/keyword.json` |
| TF-IDF plus logistic regression | 0 PASS | 4 PASS | 1.3% PASS | 80.8% PASS | Rs 2,729 PASS | `results/val/baseline.json` |
| PyTorch model (mean of embeddings) | 0 PASS | 8 PASS | 1.3% PASS | 74.7% PASS | Rs 3,416 PASS | `results/val/neural.json` |
| PyTorch model, our own embedding layer | 0 PASS | 8 PASS | 1.3% PASS | 74.7% PASS | Rs 3,416 PASS | `results/val/neural_own.json` |
| Baseline, stopwords removed (alternative) | 0 PASS | 3 PASS | 2.1% PASS | 81.3% PASS | Rs 2,919 PASS | `results/val/baseline_stop_safe.json` |
| Neural, stopwords removed (alternative, both embeddings) | 1 PASS | 10 PASS | 2.3% PASS | 76.9% PASS | Rs 4,725 PASS | `results/val/neural_stop.json` |

## Verdict on the frozen test

Frozen-test runs at tag `v1-freeze`, written by `client/accept.py test`. No frozen-test run has been made yet; they happen once per system on Thu 10 Dec.

| System | Fraud missed (of 240), limit 4 | Out-of-scope auto-routed (of 300), limit 30 | Misroutes among auto-routed, limit 3% | Auto-routed, at least 70% | Cost per 1,000, below Rs 12,000 | Verdict |
|---|---|---|---|---|---|---|
| Keyword router (the client's) | | | | | | |
| TF-IDF plus logistic regression | | | | | | |
| PyTorch model | | | | | | |

## How to run it

```
bash setup.sh                     # CPU-only PyTorch and the libraries (a few minutes)
python client/build_data.py       # downloads and checks the data; builds the frozen test (under a minute)
python src/predict.py "There is a payment on my card I did not make"   # route one message with the saved model, no training
bash run_baseline.sh              # rebuilds the split, scores the keyword router, trains and scores the baseline (about 1 minute)
bash run_neural_own.sh            # same model with our own hand-written embedding layer (src/neural_own.py)
bash run_neural.sh                # trains the neural model, redraws its loss curve and trade-off chart, scores it (about 30 seconds)
python src/loss_chart.py          # redraws results/neural_loss.png from results/neural_loss.csv
bash score_field_b.sh             # once data/field_b.csv exists: agreement, leak check and all three systems scored
python src/chart.py baseline      # regenerates results/baseline_tradeoff.png from saved results (seconds)
python src/keyword_router.py --text "I lost my card"     # route one message with the client's keyword router
python -m pytest -q               # guardrail, contract and reproducibility tests
bash run_stopwords.sh             # stopword versions of all three models (DEC-011 to DEC-013); python src/stopwords.py --show prints the list
```

`src/predict.py` routes one message with the saved baseline (or `--model neural`) and prints the queue or HUMAN, the confidence and the reason; `--json` gives machine-readable output. Empty or nonsense input goes to HUMAN. `python -m pytest -q` runs 30 guardrail and reproducibility tests (about 6 seconds). All settings that change results live in `src/settings.py` and `config/operating_point.json`; the seed is 42.

## Figures

All regenerated from committed result files by `python src/visualize.py` (about 10 seconds; writes `results/figures/`). The threshold charts are `python src/chart.py baseline|neural`; the loss curve is `python src/loss_chart.py`.

| Figure | What it shows |
|---|---|
| ![](../results/figures/systems_comparison.png) | The bank's five terms on validation for all three systems, each at its own operating point, with the client's limits |
| ![](../results/figures/cost_vs_threshold.png) | Cost per 1,000 messages against the threshold for the baseline and the neural model, with each chosen point |
| ![](../results/figures/field_a_vs_validation.png) | Field sample A against validation: automation halves, and the neural model starts missing fraud |
| ![](../results/figures/confusion_baseline.png) | Baseline confusion matrix on validation, including HUMAN |
| ![](../results/figures/confusion_neural.png) | Neural confusion matrix on validation |
| ![](../results/figures/embedding_map.png) | Our own learned word vectors (`src/neural_own.py`) projected to 2-d: cash, fraud and charges words form separate regions |
| ![](../results/figures/data_queue_mix.png) | Queue mix of training against the frozen test (labels only) |
| ![](../results/figures/data_intent_counts.png) | Training messages per intent, grouped by queue |
| ![](../results/baseline_tradeoff.png) | Baseline threshold trade-off, with and without the fraud rule |
| ![](../results/neural_tradeoff.png) | Neural threshold trade-off |

## Training-set metrics and the generalisation gap

`python src/train_metrics.py` (about 30 seconds) scores both shipped models on the training split and on validation with the same metrics: intent and queue accuracy, macro F1 over the 7 queues, fraud recall, the bank's terms via `client/accept.py`, and a new metric, the **Fraud Safety Rate**: the share of fraud messages that end in FRAUD or with a person, never in a wrong queue. The gap (train minus validation) shows how much each model memorises. Training numbers are only used to measure the gap, never to choose a setting. Files: `results/train_metrics.json`, `results/train_metrics.md`, `results/train/*`.

| Metric | Baseline train | Baseline val | Gap (train - val) | Neural train | Neural val | Gap (train - val) |
|---|---|---|---|---|---|---|
| intent_accuracy | 99.9% | 88.6% | 11.3% | 98.1% | 89.1% | 9.1% |
| queue_accuracy | 99.9% | 96.1% | 3.8% | 99.5% | 97.0% | 2.5% |
| macro_f1_queues | 99.9% | 95.7% | 4.3% | 99.5% | 96.5% | 3.0% |
| fraud_recall | 99.9% | 89.9% | 9.9% | 99.3% | 89.9% | 9.3% |
| fraud_safety_rate | 100.0% | 100.0% | 0.0% | 100.0% | 100.0% | 0.0% |
| auto_routed | 98.3% | 80.8% | 17.5% | 87.7% | 74.7% | 13.0% |
| misroutes_among_auto | 0.0% | 1.3% | -1.3% | 0.0% | 1.3% | -1.2% |
| cost_per_1000 | Rs 215 | Rs 2,729 | Rs -2,514 | Rs 1,490 | Rs 3,416 | Rs -1,926 |

Both models are near-perfect on messages they have seen (baseline intent accuracy 99.9%) and about 11 points lower on validation, which is the expected overfitting gap; the neural model's early stopping keeps its gap smaller (9.1 points). The Fraud Safety Rate is 100% on both sets for both models: the fraud rule catches every fraud message the top queue gets wrong (fraud recall on validation is 89.9%). Intent accuracy on validation (88.6% baseline, 89.1% neural) is below the vendor's quoted 93%, yet both systems pass all five of the bank's terms, which is the bank's second claim in numbers: a single accuracy figure does not decide the bank's cost.

## Latency

Measured with `python src/latency.py` on 1,000 validation messages one at a time (after 20 warm-up calls), plus one batch of all 1,595 validation messages for throughput. Results are in `results/latency.json` and `results/latency.md`.

| System | Load (s) | p50 per message (ms) | p95 (ms) | p99 (ms) | Throughput (messages/s, batch) |
|---|---|---|---|---|---|
| keyword | 0.00 | 0.01 | 0.02 | 0.04 | 104,006 |
| baseline | 0.88 | 0.43 | 0.65 | 0.75 | 23,560 |
| neural | 0.03 | 0.04 | 0.08 | 0.09 | 47,505 |
| neural_own | 0.00 | 0.08 | 0.12 | 0.14 | 52,446 |

Cold start of `python src/predict.py` (baseline, includes Python and library start-up): 1.1 s. Machine: Linux-6.18.44-fc-v1362-x86_64-with-glibc2.39, 4 CPUs, torch threads 4.

Every system answers one message in well under 1 ms, so routing speed is not a constraint for the support inbox. The neural models are about 5 to 10 times faster per message than the TF-IDF baseline. The only noticeable cost is the 1.1 s cold start of the command-line tool, which is paid once per process, not per message.

## Architecture

```mermaid
flowchart LR
  M[Message] --> N[Normalise text<br/>src/text.py]
  N --> G0{Empty or no known word?}
  G0 -- yes --> H[HUMAN]
  G0 -- no --> V[TF-IDF words + word pairs]
  V --> LR[Logistic regression<br/>77 intents + out of scope<br/>models/baseline.pkl]
  LR --> S[Sum intent probabilities<br/>into 7 queues]
  S --> D{Operating point<br/>config/operating_point.json}
  D -- out of scope on top --> H
  D -- FRAUD on top, p >= 0.50 --> F[FRAUD queue]
  D -- other queue on top but FRAUD p >= 0.05 --> H
  D -- top queue p >= 0.50 --> Q[That queue]
  D -- below 0.50 --> H
  Q & F & H --> A[client/accept.py scores the predictions file]
```

A message is normalised the same way the client's scorer does, turned into a TF-IDF vector and scored by logistic regression over the 77 Banking77 intents plus an out-of-scope class. Intent probabilities are summed into the bank's seven queues, and the operating point decides between a queue and a person; any doubt about fraud goes to a person, never to another queue.

## Decisions that shaped the system

| Decision | Alternatives eliminated, with numbers | Entry |
|---|---|---|
| Split grouped by text, stratified by intent, 15% validation, seed 42 | 10% (scaled fraud limit too coarse, 3 to 4 rows for the smallest intent); 20% (less training data for small fraud intents); unstratified (small intents can get 0 rows) | `docs/DECISIONS.md` DEC-001 |
| Drop 26 training rows also present in held-out sets | Keep and report (0.8% of the frozen test would measure memory) | DEC-002 |
| Keyword router is the reference only | Ship as is: Rs 63,877 per 1,000, 43 of 119 fraud missed | DEC-003 |
| Baseline operating point: threshold 0.50, fraud rule 0.05 | No fraud rule at 0.70 (72.6% auto, Rs 3,488); lowest cost 0.20/0.55 (Rs 2,513 but fragile on fraud); most automation 0.30 (13 of 100 out of scope, fails) | DEC-004 |
| Baseline model: 77 intents + out of scope, words and word pairs | Train on 7 queues (2 fraud missed, Rs 5,076); no out-of-scope training (Rs 2,739); single words (7 of 100 out of scope) | DEC-005 |
| Neural model: mean of embeddings, kept epoch 11 | LSTM and larger embeddings not tried, reasons given | DEC-006 |
| Operating point for the neural model: 0.92 + fraud 0.05 | 0.50 (41 of 100 out of scope); 0.85 (1 fraud missed); 0.90 (11 of 100 out of scope); 0.95 (68.9% auto) | DEC-007 |
| Keep both embedding layers (library and our own) | Identical numbers on validation and field A, so neither replaces the other | DEC-009 |
| No stopword removal in the shipped models; stopword versions of all three kept alongside; any stopword list keeps negations and fraud signal words | Removing stopwords (negations protected): Rs 2,919 vs Rs 2,729 on validation and 4 of 90 fraud missed on field A vs 0 | DEC-011 to DEC-013 |
| Baseline stays the ship candidate | Neural: Rs 3,416 vs Rs 2,729 on validation; 4 of 90 fraud missed on field sample A vs 0 | DEC-008 |
| The one change from the error sheet: weight out-of-scope training 5x | Predicted 4 to at most 2 out of scope; got 4 (unchanged), Rs 2,746 vs Rs 2,729; v1 kept | DEC-010 |

**Stopping rule for the neural model** (written in `src/settings.py` before training): keep the weights of the epoch with the lowest validation loss, and stop when validation loss has not improved for 5 epochs in a row, or at 60 epochs. Validation loss was lowest (0.629) at epoch 11, rose for the next 5 epochs, so training stopped at epoch 16 and epoch 11 was kept (`results/neural_loss.csv`, `results/neural_loss.png`).

![Neural loss curves](../results/neural_loss.png)

## Field samples

| Sample | What it is | Result | Evidence |
|---|---|---|---|
| A | 360 banking and card messages written for CLINC150 | Keyword router: 26 of 90 fraud missed, Rs 151,078 per 1,000. Baseline: 0 of 90 fraud missed, 36.7% auto-routed, 7.6% misroutes, Rs 8,711. Neural: 4 of 90 fraud missed, 37.2% auto-routed, 7.5% misroutes, Rs 30,867 | `results/field/a_keyword.json`, `results/field/a_baseline.json`, `results/field/a_neural.json` |
| B | 40 messages written by people outside the team; collection started (`docs/FIELD_B_COLLECTION.md`) | Not yet collected; `bash score_field_b.sh` scores it in one command | `results/field/b_*.json`, `results/field/b_agreement.txt` |

On field sample A both models auto-route less than half as often as on validation, and the neural model misses 4 fraud messages ("please stop my account", "how to report a lost card") at 0.96 to 1.00 confidence, because CLINC150 writers word their requests differently from Banking77. That is early evidence against the client's third claim, "our customers write the same way as the messages in your data"; field sample B tests it with Indian wording.

## The client's three claims

| Claim | Answer so far | Evidence |
|---|---|---|
| 1. About one message in five lands in the wrong queue | Roughly right: the keyword router sends 23.0% of what it auto-routes, 16.9% of all messages, to a wrong queue | `results/val/keyword.json`, DEC-003 |
| 2. A vendor's 93% on 77 intents; can you beat it? | Open. A single accuracy figure hides the cost that matters (fraud in the wrong queue); our 50-message read suggests label noise of 2% to 14% at intent level | `docs/DATA_AUDIT.md` section 6 |
| 3. Customers write the same way as the data | Doubtful: field sample A auto-routes 36.7% against 80.8% on validation; Banking77 has 0 mentions of UPI, rupee or KYC | `results/field/a_baseline.json`, `docs/DATA_AUDIT.md` section 7 |

## Known limitations

- Training data is UK/EU banking language: 0 mentions of UPI, rupee, KYC, Aadhaar, NEFT or IMPS, and no Hinglish (`results/audit.txt`).
- Out-of-scope training uses only 100 CLINC150 messages; general questions phrased like "where does X come from" are still routed to ACCOUNT (`docs/ERROR_SHEET.csv`).
- The one change (DEC-010, out-of-scope weighting) did not reduce out-of-scope auto-routing; general questions that share words with banking intents still need more varied training data.
- The fraud rule sends more messages to a person; on validation it costs about 3 points of automation compared with no rule at the same threshold (`results/val/baseline_sweep.csv`).
- The neural model is overconfident: on field sample A it left 4 fraud messages in ACCOUNT or CARDS at 0.96 or higher confidence, so a confidence threshold cannot catch them (`results/field/a_neural.json`).
- The 50-message label read has one reader so far (`docs/label_read.csv`).

## Team and roles

| Member | GitHub | Role | Main video chapter |
|---|---|---|---|
| Adi | AJ913 | Data and Evaluation, Baseline and Operating-Point, Neural Model, Product and Field | |

Who did what: `docs/CONTRIBUTIONS.md`.

## Videos

Main video, `video/main.mp4`, <length>. Chapters: <mm:ss member, part>; <...>.

Top-up video, `video/topup.mp4`, <length>. Changes shown, each with its commits: <change: commit hashes>; <...>.

## How we used AI

<Three or four sentences: which tools, for what, what you rejected.>

## Data sources and licences

- Banking77: Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders", PolyAI. CC BY 4.0. https://github.com/PolyAI-LDN/task-specific-datasets
- CLINC150: Larson et al. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP. CC BY 3.0. https://github.com/clinc/oos-eval
- Field sample B: messages written for this project by people outside the team, with personal details removed.

The files in `client/` come from the client and are used unchanged.
