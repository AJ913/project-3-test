# Product requirements: support inbox triage for the bank

| Owner | Reviewed by | Version and date | Pull request |
|---|---|---|---|
| Role 4 (Product and Field Owner) | Role 1, Role 2 | v1, Mon 7 Dec 2026 | PR #1 (Stage 1) |

## T: Task. The problem in the client's money

An Indian digital bank receives ~40,000 customer support messages per week across a savings account and prepaid multi-currency travel card. Under the bank's illustrative cost model (all rupee figures invented for teaching), reading every message by hand costs **Rs 12,000 per 1,000 messages** (Rs 4.80 lakh/week), while the bank's current regex keyword router (`client/keyword_rules.csv`) misroutes **23.1%** of auto-routed validation messages and misses **63 of 162 fraud messages**, costing **Rs 69,910 per 1,000 messages** (`results/val/keyword.json`). Our triage CLI (`python -m src.predict`) decides for every incoming message whether to auto-route it to one of the 7 operational queues (`FRAUD`, `CARDS`, `CHARGES`, `TRANSFERS`, `TOPUPS`, `ACCOUNT`, `CASH`) or defer it to a triage agent (`HUMAN`), returning calibrated confidence, fraud probability, entropy, a `reason_code`, and top-3 candidate intents.

**Users and their journey.** Every ticket touches the **customer** (who needs fast action, especially immediate card freeze on fraud), the **auto-triage CLI** (Freshdesk hook), **triage agents** (`HUMAN` deferrals prioritized by `fraud_safety_veto`), **specialist queue agents** (7 desks), the **fraud desk** (the only team authorized to freeze cards within minutes), and the **operations lead** (who audits weekly cost and change requests).

```mermaid
flowchart LR
  A[Customer message arrives] --> B{Stage 1: Empty, <2 alpha, or 100% OOV?}
  B -- Yes --> H1[HUMAN: input_guardrail, Rs 12]
  B -- No --> C[Calibrated 78-class model + 77-to-7 marginalization]
  C --> D{Stage 2: p_oos > tau_oos OR H_norm > tau_H?}
  D -- Yes --> H2[HUMAN: oos_or_high_entropy, Rs 12]
  D -- No --> E{Stage 3: p_FRAUD >= tau_fraud_route?}
  E -- Yes --> F[Auto-route FRAUD Desk: freeze card]
  E -- No --> G{p_FRAUD >= 0.006 OR fraud cue + low margin?}
  G -- Yes --> H3[HUMAN Priority Fraud Review: fraud_safety_veto, Rs 12]
  G -- No --> I{Stage 4: p_q* >= tau_main AND E Cost < Rs 12?}
  I -- Yes --> Q[Auto-route queue q* + top-3 intents]
  I -- No --> H4[HUMAN: below_confidence_threshold, Rs 12]
```

## R: Risk. What each wrong call costs

| Wrong call | Who is hurt, and how | Cost in the client's model | Cost the model leaves out |
|---|---|---|---|
| A fraud message routed to a non-fraud queue | Customer & bank: stolen/compromised card stays live in non-fraud backlog while unauthorized spend continues | **Rs 2,040** (Rs 40 re-route + Rs 2,000 live-card penalty) | Direct financial fraud loss, RBI regulatory dispute liability, permanent customer churn |
| A misroute between two ordinary queues | Receiving agent wastes SLA time moving ticket; customer waits longer | **Rs 40** | Repeat follow-up tickets creating inbox load amplification |
| An out-of-scope message auto-routed | Specialist agent loses focus on non-banking noise | **Rs 40** (counts as a misroute) | SLA queue pollution during peak banking outages |
| A clear banking message handed to a person | Triage team spends manual capacity on routine queries | **Rs 12** | Triage desk bottleneck if automation falls below 70% |

## I: Inputs. What you have and what you lack

- **Data sources (`docs/DATA_AUDIT.md`):** Banking77 train (10,003 messages, 77 intents mapped via unmodified `client/intent_to_queue.csv`) split via duplicate-grouped 77-intent stratification into `data/splits/train.csv` (8,002) and `data/splits/val.csv` (2,001 + 100 `data/oos_val.csv` = 2,101), plus optional `data/oos_train.csv` (100), sealed `data/frozen_test.csv` (3,380, SHA-256 `6f0c377f...`), and `data/field_a.csv` (360 CLINC150 messages, SHA-256 `cda57b14...`).
- **Biggest weakness for an Indian bank:** Banking77 is a UK/European fintech corpus containing **0 occurrences** of core Indian terms (`UPI`, `IMPS`, `NEFT`, `IFSC`, `RuPay`, `Aadhaar`, `KYC`, `OTP`, `PAN`, `rupee`/`INR`), and lacks live CRM/account state (card freeze status, courier feed, declined auth logs).
- **How Field Sample B tests this gap:** Once collected from real people outside the team (40 messages, independently double-labeled via `client/accept.py agree`), Field Sample B measures how coverage, misroutes, and fraud safety behave on genuine Indian customer wording without ever training on it.

## Scope and non-goals

- **In scope:** Single-message and batch CLI (`src/predict.py`), three scored systems (keyword router, TF-IDF + LR, PyTorch `TriageEmbeddingBag` + packed BiLSTM ablation), validation-only calibration & Bayes-risk operating points, 30-error audit + one controlled improvement, Field Sample A & B evaluation, and formal taxonomy change requests (`docs/CHANGE_REQUESTS.md`).
- **Not in scope this week:** Auto-replying directly to customers; mutating the official `client/intent_to_queue.csv` map before client sign-off; integrating live CRM/core-banking APIs; training on historical router-labeled bank logs; or supporting multi-label routing schemas.

## Success measures linked to the client terms

| Client term | How we measure it | Our target on validation, with margin | Evidence file |
|---|---|---|---|
| Fraud messages auto-routed to a wrong queue | `client/accept.py score` | **0 of 162** (bank limit: ≤ 2 of 162 / ≤ 4 of 240 on frozen test) | `results/val/baseline.json` (**0 / 162**) |
| Out-of-scope messages auto-routed | `client/accept.py score` | **≤ 5 of 100** (bank limit: ≤ 10 of 100 / ≤ 30 of 300) | `results/val/baseline.json` (**3 / 100**) |
| Misroutes among auto-routed messages | `client/accept.py score` | **≤ 2.2%** (bank limit: ≤ 3.0%) | `results/val/baseline.json` (**1.4%**) |
| Messages auto-routed | `client/accept.py score` | **≥ 75.0%** (bank limit: ≥ 70.0%) | `results/val/baseline.json` (**83.9%**) |
| Cost per 1,000 messages | `client/accept.py score` | **< Rs 4,000** (bank limit: < Rs 12,000) | `results/val/baseline.json` (**Rs 2,412**) |

Validation targets include safety buffers (e.g., 0 fraud misses and ≤ 5% OOS instead of sitting on the boundary) so small sampling variance on the unseen frozen test cannot flip a PASS to a FAIL.

## A: Alternatives. Eliminated one at a time, with a number

| Option | What it is | Evidence for | Evidence against | The deciding number | Verdict and date |
|---|---|---|---|---|---|
| Bank keyword router (`client/keyword_rules.csv`) | 7 priority regex rules | Fast, transparent, 74.8% auto | 23.1% misroutes, 63/162 fraud misses | **Rs 69,910 / 1,000** (`results/val/keyword.json`) | Eliminated, Mon 7 Dec (`DEC-002`) |
| Direct 7-queue + OOS LR (`Alt A`) | Train LR directly on 7 queues + `OUT_OF_SCOPE` | Simpler 8-class head | Loses fine-grained entropy signal & misses fraud | **Rs 4,428 / 1,000**, 1 fraud miss (`results/val/ablations.json`) | Eliminated, Tue 8 Dec (`DEC-003`) |
| Single symmetric threshold (`Alt D`) | One cutoff τ=0.83, no fraud veto or entropy gate | 85.4% auto on Val | 6/100 OOS (breaches buffer); zero protection on `p_FRAUD >= 0.006` | **6 / 100 OOS**, unguarded Rs 2,000 tail (`results/val/ablations.json`) | Eliminated, Tue 8 Dec (`DEC-003`) |
| PyTorch `TriageEmbeddingBag` (MLP) | Learned unigram+bigram embeddings + LayerNorm + GELU MLP | Passes all 5 val terms (0 fraud, 3 OOS, 79.0% auto) | Higher val cost & worse Field A fraud safety (8/90) than classical | **Rs 2,919 / 1,000** Val; **Rs 53,478 / 1,000** Field A (`results/val/neural.json`, `results/field/a_neural.json`) | Kept as System 3; not default (`DEC-004`) |
| **Word+Char TF-IDF + Balanced 78-Class LR + OOF Noise + Bayes Cascade** | 77-to-7 marginalization, temperature T=0.581, 4-stage fraud veto | Best val cost, 0 fraud misses, flips Field A fraud FAIL→PASS | Still defers unfamiliar Indian/US wording to `HUMAN` | **Rs 2,412 / 1,000** Val (`results/val/baseline.json`); **1/90 fraud** Field A (`results/field/a_baseline_after.json`) | **Kept as default**, Tue 8 Dec (`DEC-005`) |

## G: Guardrails. When the system refuses and hands over

1. **Empty / whitespace / `< 2` alphabetic characters:** immediate `HUMAN` (`confidence: 0.0`, `reason_code: "empty_or_invalid_input"`) — verified by `tests/test_triage.py::test_empty_or_invalid_inputs_go_to_human`.
2. **Zero in-vocabulary tokens (`oov_ratio == 1.0`, e.g., `"asdfghjkl 12345 ???"`):** immediate `HUMAN` (`reason_code: "zero_vocab_overlap"`) — verified by `tests/test_triage.py::test_zero_vocab_nonsense_goes_to_human`.
3. **Out-of-scope or high 77-intent entropy (`p_oos > tau_oos` OR `H_norm > tau_H`):** defer to `HUMAN` (`reason_code: "oos_or_high_entropy"`) — verified by `tests/test_triage.py::test_oos_message_defers_to_human`.
4. **Asymmetric Fraud Safety Veto (`tau_fraud_veto <= p_FRAUD < tau_fraud_route`, or high-risk fraud cue with low margin):** defer to Priority Fraud Review (`HUMAN`, `reason_code: "fraud_safety_veto"`), never routing to a non-fraud queue — verified by `tests/test_triage.py::test_fraud_and_multi_intent_safety_veto`.
5. **Non-fraud confidence & Bayes expected cost (`p_q* < tau_main` OR `40(1 - p_q*) + 2000 * p_FRAUD >= 12`):** defer to `HUMAN` (`reason_code: "below_confidence_threshold"`).

## E: Evidence that would change the decision

- **Kill criterion 1 (Frozen test safety):** Any system exceeding **4 of 240 fraud misses** or **30 of 300 OOS auto-routed** on `data/frozen_test.csv` at `v1-freeze` will not be recommended to ship.
- **Kill criterion 2 (Frozen test economics):** Any system with **< 70% auto-routed**, **> 3% auto-routed misroutes**, or **cost ≥ Rs 12,000 / 1,000** on `data/frozen_test.csv` will not ship.
- **Kill criterion 3 (Field Sample B safety):** Once real human-collected `data/field_b.csv` is scored, if the recommended model misses **> 1 fraud message** on real Indian customer wording, we halt direct go-live and restrict rollout to shadow mode with Indian-domain adaptation (`v2-improved`).

## Risks to the project this week

| Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|
| Premature or dirty frozen-test runs breaking evaluation hygiene | Medium | High | `src/evaluate.py` blocks `--run-frozen-test` without `--confirm-freeze` and refuses dirty git trees; zero runs before Thu 10 Dec | Role 1 |
| Synthetic or poorly labeled Field Sample B invalidating R6 | Medium | High | Zero synthetic data committed; empty `data/field_b_template.csv` + `client/accept.py agree` workflow ready for real outside writers | Role 4 |
| Domain shift from UK Banking77 to Indian/US phrasing causing silent fraud misses | High | High | Asymmetric `0.006` fraud safety veto + lexical fraud cue veto verified on Field Sample A (`1/90` fraud misses) | Role 2 |
| Neural model overfitting small 77-intent training set | Medium | Medium | Pre-declared `patience=5, min_delta=1e-4` early stopping, Dropout 0.3, `label_smoothing=0.05`, full per-epoch logging | Role 3 |
