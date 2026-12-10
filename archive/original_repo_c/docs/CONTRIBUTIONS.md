# Who did what

Marks are individual. Each member's marks rest on that member's own commits, reviews, answers and chapter in the main video. Replace each member slot below with the team's real names, GitHub handles, and merged PR numbers as each member commits their own block.

## Rules every member follows

1. Commit under your own GitHub account, with the name and email of that account.
2. Every change lands through a pull request reviewed by a named teammate. Nobody merges their own pull request.
3. Work done in a pair carries a `Co-authored-by:` line in the commit message for the second person.
4. Every member has a chapter in the main video and explains their own part in it.
5. Any member may be asked about any part of the project, so read every pull request your team merges.

## Roles

| Role | Owns in code | Owns as a decision |
|---|---|---|
| Data and Evaluation Owner | `src/data.py`, `src/keyword_router.py`, `src/evaluate.py`, `data/splits/`, `docs/DATA_AUDIT.md`, final frozen-test runs at `v1-freeze` | What counts as a fair, leak-free test (`DEC-001`, `DEC-002`) |
| Baseline and Operating-Point Owner | `src/baseline.py`, `src/calibration.py`, `src/text_utils.py`, `configs/operating_point.json`, `results/val/tradeoff_chart.png` | The operating point and asymmetric fraud rule (`DEC-003`, `DEC-005`) |
| Neural Model Owner | `src/neural.py`, `models/neural.pt`, `models/vocab.json`, `results/val/neural_loss.csv`, `results/val/neural_loss.png` | The stopping rule, regularization, and final model choice (`DEC-004`) |
| Product and Field Owner | `src/predict.py`, `src/error_analysis.py`, `tests/test_triage.py`, `docs/PRD.md`, `docs/ERROR_SHEET.csv`, `docs/CHANGE_REQUESTS.md`, Field Sample B scoring, cost chart | Whether to ship, in the client's money (`DEC-005`) |

## Members

### Member 1 — Data and Evaluation Owner (replace with real name & GitHub handle)

| Field | Entry |
|---|---|
| Role | Data and Evaluation Owner |
| Files I own | `src/data.py`, `src/keyword_router.py`, `src/evaluate.py`, `data/splits/`, `docs/DATA_AUDIT.md` |
| Pull requests I authored | To be filled upon GitHub PR merges |
| Pull requests I reviewed | To be filled upon GitHub PR reviews |
| Decisions I own | `DEC-001`, `DEC-002` |
| The one number I will defend, and its file | `0` validation rows in training (`client/accept.py leaks` PASS) and `23.1%` keyword-router misroute rate / `Rs 69,910` per 1,000 (`results/val/keyword.json`) |
| My chapter in the main video (start time) | `00:00` (Problem framing, TRIAGE PRD, leak-free splits, keyword router) |

### Member 2 — Baseline and Operating-Point Owner (replace with real name & GitHub handle)

| Field | Entry |
|---|---|
| Role | Baseline and Operating-Point Owner |
| Files I own | `src/baseline.py`, `src/calibration.py`, `src/text_utils.py`, `configs/operating_point.json`, `results/val/tradeoff_chart.png` |
| Pull requests I authored | To be filled upon GitHub PR merges |
| Pull requests I reviewed | To be filled upon GitHub PR reviews |
| Decisions I own | `DEC-003`, `DEC-005` |
| The one number I will defend, and its file | `Rs 2,412` per 1,000 validation cost with `0/162` fraud misses, `3/100` OOS auto-routed, `1.4%` misroutes, `83.9%` auto (`results/val/baseline.json`) |
| My chapter in the main video (start time) | `02:15` (TF-IDF + LR, temperature scaling, Bayes-risk cascade, 4 eliminated alternatives, trade-off chart) |

### Member 3 — Neural Model Owner (replace with real name & GitHub handle)

| Field | Entry |
|---|---|
| Role | Neural Model Owner |
| Files I own | `src/neural.py`, `models/neural.pt`, `models/neural_bilstm.pt`, `models/vocab.json`, `results/val/neural_loss.csv`, `results/val/neural_loss.png` |
| Pull requests I authored | To be filled upon GitHub PR merges |
| Pull requests I reviewed | To be filled upon GitHub PR reviews |
| Decisions I own | `DEC-004` |
| The one number I will defend, and its file | `Rs 2,919` per 1,000 validation cost (`0/162` fraud, `3/100` OOS, `79.0%` auto) checkpointed at Epoch `26/31` (`results/val/neural.json`, `results/val/neural_loss.csv`) |
| My chapter in the main video (start time) | `04:45` (`TriageEmbeddingBag` vs linear head vs packed `TriageBiLSTM`, pre-declared stopping rule, loss curves) |

### Member 4 — Product and Field Owner (replace with real name & GitHub handle)

| Field | Entry |
|---|---|
| Role | Product and Field Owner |
| Files I own | `src/predict.py`, `src/error_analysis.py`, `tests/test_triage.py`, `docs/PRD.md`, `docs/ERROR_SHEET.csv`, `docs/CHANGE_REQUESTS.md`, Field Sample B scoring, cost chart |
| Pull requests I authored | To be filled upon GitHub PR merges |
| Pull requests I reviewed | To be filled upon GitHub PR reviews |
| Decisions I own | `DEC-005` (ship recommendation & Field Sample evaluation) |
| The one number I will defend, and its file | Field Sample A fraud misses cut from `2/90` (FAIL) to `1/90` (PASS) and cost cut from `Rs 19,789` to `Rs 13,800` per 1,000 (`results/field/a_baseline_before.json` → `results/field/a_baseline_after.json`) |
| My chapter in the main video (start time) | `07:00` (Field Samples A & B, zero-retraining CLI guardrails, ship recommendation in rupees) |
