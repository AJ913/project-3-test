# Support Inbox Triage: Auto-Triage for an Indian Digital Bank

Applied ML auto-triage engine for an Indian digital bank (~40,000 support messages/week) that routes every incoming message to one of seven operational queues (`FRAUD`, `CARDS`, `CHARGES`, `TRANSFERS`, `TOPUPS`, `ACCOUNT`, `CASH`) or defers it to a person (`HUMAN`). On the fixed validation split (`n = 2,101`, scored by unmodified `client/accept.py score`), the default TF-IDF + Logistic Regression model with 4-stage Bayes-risk guardrails reduces expected triage cost from **Rs 12,000** (all-human) and **Rs 69,910** (the bank's keyword router) down to **Rs 2,412 per 1,000 messages** (0/162 fraud misses, 3/100 OOS auto-routed, 1.4% misroutes, 83.9% auto-routed) while leaving `data/frozen_test.csv` sealed until Thursday 10 Dec (`v1-freeze`).

Build 3, Cohort 2, IIT Gandhinagar PG Diploma in AI-ML and Agentic AI Engineering. The client and every business figure are invented for teaching. Freshworks and Freshdesk are named to make the scenario concrete; Freshworks did not supply this project or its data.

## Verdict on the frozen test

**Status: Sealed until Stage 4 Freeze (Thu 10 Dec 2026, `v1-freeze`).** Zero frozen-test runs have been executed early (`results/test_runs.log` does not exist yet; verified by `tools/pm_review.py`). On Thursday 10 Dec, after committing all final code/models/Field B results cleanly (`git status` clean), Role 1 will run the single-shot official frozen test via:

```bash
python -m src.evaluate --run-frozen-test --confirm-freeze
# Runs unmodified `python client/accept.py test --pred results/final/<name>.csv --name <name>`
# once each for keyword, baseline, and neural on data/frozen_test.csv (sha256: 6f0c377f...).
```

### Official Frozen-Test Table (To Be Populated Only From `results/final/*.json` at `v1-freeze`)

| System | Fraud missed (of 240), limit 4 | Out-of-scope auto-routed (of 300), limit 30 | Misroutes among auto-routed, limit 3% | Auto-routed, at least 70% | Cost per 1,000, below Rs 12,000 | Verdict |
|---|---|---|---|---|---|---|
| Keyword router (the client's) | _Pending Thu 10 Dec freeze_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ |
| TF-IDF plus logistic regression | _Pending Thu 10 Dec freeze_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ |
| PyTorch model | _Pending Thu 10 Dec freeze_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ | _Pending_ |

### Current Validation Guide Table (Scored by Unmodified `client/accept.py score` on `data/splits/val.csv`, n = 2,101)

| System | Fraud missed (of 162), guide ≤ 2 | Out-of-scope auto-routed (of 100), guide ≤ 10 | Misroutes among auto-routed, guide ≤ 3% | Auto-routed, guide ≥ 70% | Cost per 1,000, guide < Rs 12,000 | Guide Verdict | File |
|---|---:|---:|---:|---:|---:|---|---|
| Keyword router (`client/keyword_rules.csv`) | 63 / 162 | 2 / 100 | 363 / 1,571 (23.1%) | 74.8% | Rs 69,910 | FAIL | `results/val/keyword.json` |
| TF-IDF + LR (Stage 2 word-only, before) | 0 / 162 | 5 / 100 | 31 / 1,713 (1.8%) | 81.5% | Rs 2,806 | PASS | `results/val/baseline_before.json` |
| **TF-IDF + LR (Stage 4 word+char+OOF, default)** | **0 / 162** | **3 / 100** | **25 / 1,762 (1.4%)** | **83.9%** | **Rs 2,412** | **PASS** | `results/val/baseline.json` |
| PyTorch `TriageEmbeddingBag` (MLP) | 0 / 162 | 3 / 100 | 21 / 1,660 (1.3%) | 79.0% | Rs 2,919 | PASS | `results/val/neural.json` |

Based on validation and unseen Field Sample A evidence (`results/val/baseline.json`, `results/field/a_baseline_after.json`), we currently recommend **TF-IDF + Logistic Regression (`baseline`: Rs 2,412/1k Val, 1/90 fraud miss on Field A)** over `TriageEmbeddingBag` (`Rs 2,919/1k` Val, `8/90` fraud misses on Field A), subject to passing all five terms on the Thursday `v1-freeze` run and real human Field Sample B.

## How to run it

```bash
bash setup.sh                                                  # CPU-only PyTorch and minimal dependencies (~60s)
python client/build_data.py                                    # downloads & verifies official frozen_test.csv (6f0c377f...) and field_a.csv (cda57b14...) (~5s)
python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv   # verifies 0 leakage (~1s)
python -m src.predict --text "There's a payment on my card I don't recognise."          # route one message with saved model, zero training (~1s)
python -m src.predict --text ""                                # guardrail check: empty input -> HUMAN (~1s)
python -m src.calibration --plot-tradeoff                      # regenerates results/val/tradeoff_chart.png in one command (~2s)
pytest -q tests/test_triage.py                                 # smoke, guardrail, latency, and leak tests (~6s)
```

To reproduce all validation & Field Sample A results from scratch (models and results are already committed):

```bash
python -m src.data && python -m src.keyword_router && python -m src.baseline && python -m src.neural && python -m src.error_analysis && python -m src.evaluate --field-a --val-table
```

On a standard 2-core Codespace, setup + `build_data.py` + `accept.py leaks` + `predict.py` + `plot-tradeoff` + `pytest` completes in **under 3 minutes**.

## Architecture

```mermaid
flowchart TD
  IN[Incoming Customer Message] --> G1{Stage 1: Empty / <2 alpha / 100% OOV?}
  G1 -- Yes --> H1[HUMAN: input_guardrail]
  G1 -- No --> MOD[Saved Model in models/: baseline.joblib or neural.pt]
  MOD --> CAL[Temperature Scaling T + 77-to-7 Queue Marginalization + 77-Intent Entropy H_norm]
  CAL --> G2{Stage 2: p_oos > tau_oos OR H_norm > tau_H?}
  G2 -- Yes --> H2[HUMAN: oos_or_high_entropy]
  G2 -- No --> G3{Stage 3: p_FRAUD >= tau_fraud_route?}
  G3 -- Yes --> FR[Auto-Route: FRAUD]
  G3 -- No --> GV{p_FRAUD >= 0.006 OR fraud cue + low margin?}
  GV -- Yes --> H3[HUMAN Priority Fraud Review: fraud_safety_veto]
  GV -- No --> G4{Stage 4: p_q* >= tau_main AND E Cost < Rs 12?}
  G4 -- Yes --> Q[Auto-Route: q* + Top-3 Intents JSON]
  G4 -- No --> H4[HUMAN: below_confidence_threshold]
  CFG[configs/operating_point.json] -. locked thresholds .-> CAL
  ACC[Unmodified client/accept.py] -. scores batch CSVs .-> Q
```

Every incoming message passes through `src/predict.py`, which loads saved model artifacts from `models/` and validation-calibrated thresholds from `configs/operating_point.json` without retraining. Calibrated 78-class probabilities (77 Banking77 intents + explicit `OUT_OF_SCOPE`) are marginalized into 7 queues, checked against pre-summation 77-intent Shannon entropy $H_{\text{norm}}(p_{77})$ (preventing 21-intent `CARDS` from inflating uniform OOS probabilities) and the asymmetric `0.006` Bayes-risk fraud veto ($2000 \times 0.006 = \text{Rs } 12$). All official validation, field, and freeze-day metrics are scored strictly by unmodified `client/accept.py`.

## Decisions that shaped the system

| Decision | Alternatives eliminated, with numbers | Entry |
|---|---|---|
| Baseline architecture & Bayes-risk operating point (`Rs 2,806/1k` Stage 2 Val; `0/162` fraud, `5/100` OOS) | Keyword router (`Rs 69,910/1k`, 63 fraud misses); Alt A direct 7-queue (`Rs 4,428/1k`, 1 fraud miss); Alt B no `oos_train` (`Rs 2,968/1k`, 7/100 OOS); Alt C unweighted LR (`Rs 2,791/1k`, leaves rare intents exposed on uniform test); Alt D single threshold τ=0.83 (`6/100` OOS, unguarded fraud tail) | `docs/DECISIONS.md` `DEC-002`, `DEC-003` |
| Neural model choice (`TriageEmbeddingBag` MLP: `Rs 2,919/1k` Val, `0/162` fraud, `3/100` OOS; `Rs 53,478/1k` Field A) | Single linear head (`Rs 4,470/1k`, 1 fraud miss, 9/100 OOS); Stretch packed `TriageBiLSTM` (`Rs 2,498/1k` Val, documented stretch ablation); kept Classical Baseline as default due to lower Val & Field A cost | `docs/DECISIONS.md` `DEC-004` |
| Stage 4 change from 30 audited errors (`docs/ERROR_SHEET.csv`): add `char_wb (3,5)` + Train-only Ying & Thomas OOF noise down-weighting | Word-only Stage 2 baseline (`Rs 2,806/1k` Val → `Rs 2,412/1k`; Field A `2/90` fraud FAIL & `Rs 19,789/1k` → `1/90` fraud PASS & `Rs 13,800/1k`); `char_wb` without OOF noise weighting (`Rs 2,433/1k` Val) | `docs/DECISIONS.md` `DEC-005` |

**Stopping rule for the neural model:** Checkpoint weights at the epoch with strictly lowest validation cross-entropy loss; terminate training after `patience = 5` consecutive epochs with no improvement ≥ `1e-4` (max 50 epochs). `TriageEmbeddingBag` checkpointed at **Epoch 26** (`val_loss = 0.5284`) and stopped at **Epoch 31** (`results/val/neural_loss.csv`, `results/val/neural_loss.png`).

## Field samples

| Sample | What it is | Result | Evidence |
|---|---|---|---|
| A | 360 CLINC150 banking and card messages (`data/field_a.csv`, `cda57b14...`, 90 fraud) | Keyword: **Rs 151,078/1k** (26/90 fraud); Baseline before: **Rs 19,789/1k** (2/90 fraud, 9.1% err, 39.7% auto); **Baseline after: Rs 13,800/1k (1/90 fraud PASS, 8.3% err, 43.3% auto)**; Neural: **Rs 53,478/1k** (8/90 fraud, 38.6% auto) | `results/field/a_keyword.json`, `a_baseline_before.json`, `a_baseline_after.json`, `a_neural.json` |
| B | **Pending real human collection (40 messages from people outside the team)** — zero synthetic messages fabricated. Template ready at `data/field_b_template.csv`; once collected and double-labeled, run `python -m src.evaluate --field-b` (runs `client/accept.py agree` and writes `results/field/b_*.json`). | _Pending real human collection by Wed 9 Dec_ | `data/field_b_template.csv`, `src/evaluate.py` |

Field Sample A already disproves Client Claim #3 (*"Our customers write the same way as the messages in your data"*): cross-dataset US wording shift (`freeze_account`, `"navy federal"`, `"reissued"`) drops automation from 83.9% to 43.3% and raises misroutes to 8.3%, yet the Stage 4 `char_wb` + OOF-noise baseline still keeps fraud misses at `1/90` (`PASS`) by deferring unfamiliar phrasing to `HUMAN`. Real human Field Sample B will test Indian banking phrasing (`UPI`, `IMPS`, `NEFT`, `Rs`, `Aadhaar KYC` — all occurring `0 / 10,003` times in Banking77 train) before Thursday's freeze.

## Known limitations

- **Label noise ceiling (Ying & Thomas, 2022):** ~10–14% of Banking77 training utterances exhibit annotation noise or intent overlap (`89.55%` 5-fold Train OOF intent accuracy; `7/50` [14%] intent disagreements in our seed-42 audit sample in `docs/DATA_AUDIT.md`), bounding raw precision until taxonomy overlaps in `docs/CHANGE_REQUESTS.md` are approved.
- **UK vs. Indian banking domain gap:** Core Indian banking terms (`UPI`, `IMPS`, `NEFT`, `IFSC`, `RuPay`, `Aadhaar`, `KYC`, `OTP`, `PAN`, `INR`/`rupees`) occur **0 times** in Banking77 train (`data/splits/split_manifest.json`), causing conservative `HUMAN` deferrals until post-pilot Indian ticket adaptation.
- **Narrow OOS training distribution (Larson et al., 2019):** `data/oos_train.csv` (100 msgs) and `data/oos_val.csv` (100 msgs) represent a small slice of open-world non-banking queries; Hinglish, code-mixed, or adversarial spam requires live drift monitoring and periodic threshold recalibration.
- **Static text-only context:** The CLI has no access to live CRM or core-banking state (card freeze status, recent declined authorizations, courier tracking), leaving genuinely underspecified messages (*"When will the transaction go through?"*) unresolvable from text alone.
- **Single-label multi-intent schema:** Messages combining two requests (*"Why was I charged Rs 500 AND how do I block my stolen card?"*) map to one queue; our Asymmetric Fraud Safety Veto ensures any fraud-bearing compound ticket escalates to `FRAUD` or Priority Fraud Review (`HUMAN`).
- **Pending human deliverables:** Real human Field Sample B (`data/field_b.csv`), team videos (`video/main.mp4`, `video/topup.mp4`), and Thursday 10 Dec single-shot `v1-freeze` frozen-test runs remain to be completed by the team on schedule.

## Team and roles

| Member | GitHub | Role | Main video chapter |
|---|---|---|---|
| Member 1 (fill real name) | `@handle-1` | Data and Evaluation Owner | `00:00` |
| Member 2 (fill real name) | `@handle-2` | Baseline and Operating-Point Owner | `02:15` |
| Member 3 (fill real name) | `@handle-3` | Neural Model Owner | `04:45` |
| Member 4 (fill real name) | `@handle-4` | Product and Field Owner | `07:00` |

Full ownership matrix and PR trail: `docs/CONTRIBUTIONS.md`.

## Videos

- **Main video (`video/main.mp4`, planned 8–10 min, due Wed 9 Dec — pending recording; script in `video/README.md`):** Planned chapters: `00:00` Role 1 (TRIAGE PRD, data audit, leak-free splits, keyword router); `02:15` Role 2 (TF-IDF + LR, calibration, Bayes-risk operating point, 4 eliminated alternatives, trade-off chart); `04:45` Role 3 (PyTorch `TriageEmbeddingBag` vs linear head & packed `TriageBiLSTM`, stopping rule, loss curves); `07:00` Role 4 (Field Samples A & B, CLI guardrails, ship recommendation in rupees).
- **Top-up video (`video/topup.mp4`, planned ~3 min, due Sun 13 Dec — pending recording):** Will cover Stage 4 30-error audit, controlled `char_wb` + OOF-noise change before/after numbers, and Thursday `v1-freeze` frozen-test runs with commit hashes.

## How we used AI

We used the Antigravity Coding Assistant for pipeline scaffolding, calibration grid-search vectorization, PyTorch training/ablation code, and test authoring, with full details kept in `ai/build_session_log.md`. Every model metric and leak check was independently generated and verified by unmodified `client/build_data.py`, `client/accept.py`, `tools/pm_review.py`, and `pytest`. We explicitly rejected an earlier standalone rewrite of `client/`, rejected synthetic Field Sample B messages, and rejected premature frozen-test runs before Thursday's `v1-freeze`.

## Data sources and licences

- Banking77: Casanueva et al. (2020), "Efficient Intent Detection with Dual Sentence Encoders", PolyAI. CC BY 4.0. https://github.com/PolyAI-LDN/task-specific-datasets
- CLINC150: Larson et al. (2019), "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction", EMNLP. CC BY 3.0. https://github.com/clinc/oos-eval
- Label-error audit reference: Ying & Thomas (2022), "Label Errors in BANKING77", Workshop on Insights from Negative Results in NLP, ACL.
- Field sample B: to be gathered from people outside the team with personal details removed (`data/field_b_template.csv`).

The files in `client/` come from the client and are used unchanged.
