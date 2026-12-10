# Decision log

Every decision follows PROVE (Partition, Reference first, One change, Verify where we did not tune, Explain and record), with every validation/field number backed by a JSON file written by unmodified `client/accept.py`.

## Index

| ID | Date | Decision in one line | Owner | Reviewed by |
|---|---|---|---|---|
| DEC-001 | Mon 7 Dec | Duplicate-grouped 77-intent split; leave 21 upstream test-norm overlaps unfiltered | Role 1 | Role 2 |
| DEC-002 | Mon 7 Dec | Replace the bank's keyword router (`client/keyword_rules.csv`) | Role 1 | Role 4 |
| DEC-003 | Tue 8 Dec | Use 77-to-7 marginalization, hybrid 78-class `oos_train`, balanced LR, and 4-stage Bayes-risk cascade | Role 2 | Role 1, Role 3 |
| DEC-004 | Tue 8 Dec | Use `TriageEmbeddingBag` (Mean+Max + GELU MLP) as System 3; keep classical baseline as default | Role 3 | Role 2 |
| DEC-005 | Tue 8 Dec | Stage 4 controlled change from 30 audited errors: add `char_wb (3,5)` + train-only OOF noise weighting | Role 2 / Role 4 | Role 1, Role 3 |

---

### DEC-001 Duplicate-grouped 77-intent split and upstream overlap handling

- **Date and owner:** Mon 7 Dec, Role 1 (Data and Evaluation Owner). **Reviewed by:** Role 2.
- **P, Partition:** Full Banking77 train (10,003 rows) partitioned via `StratifiedGroupKFold(n_splits=5, fold=0, random_state=42)` grouped by `client/accept.py norm()` text and stratified across all 77 intents (`data/splits/train.csv`: 8,002 rows; `data/splits/val.csv`: 2,001 B77 + 100 `data/oos_val.csv` = 2,101 rows).
- **R, Reference first:** Naive ungrouped random split splits 31 normalized duplicate groups across Train and Val, failing `client/accept.py leaks`.
- **O, One change:** Group by normalized text before splitting; leave the 21 upstream PolyAI Banking77 normalized punctuation/case overlaps against `frozen_test.csv` untouched in both files.
- **V, Verified where we did not tune:** Unmodified `python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv` reports `0` validation rows in train, `0` `field_a.csv` rows in train, and `Leak check passed`.
- **Alternatives eliminated:** Ungrouped stratified split (fails `accept.py leaks` on normalized duplicates); 7-queue-only stratification (under-represents 35-example rare intents like `contactless_not_working`); filtering `train.csv` against `frozen_test.csv` (rejected because inspecting test strings to edit train violates sealed-test discipline).
- **E, Explain and record:** Lock `data/splits/train.csv` and `data/splits/val.csv` from Stage 1 onward and document the 21 upstream overlaps in `docs/DATA_AUDIT.md`. Prevents inflated validation metrics that could hide Rs 2,000/miss fraud risk.
- **What would change this decision:** Any failure of `client/accept.py leaks` or discovery of leakage into `field_a.csv` or `field_b.csv`.

---

### DEC-002 Replace the bank's keyword router (`client/keyword_rules.csv`)

- **Date and owner:** Mon 7 Dec, Role 1 (Data and Evaluation Owner). **Reviewed by:** Role 4.
- **P, Partition:** Validation split `data/splits/val.csv` (2,101 messages: 162 fraud, 100 `OUT_OF_SCOPE`).
- **R, Reference first:** All-human baseline costs **Rs 12,000 / 1,000** (0% auto-routed, 0 fraud misses).
- **O, One change:** Implement and score the bank's exact 7-rule regex router from unmodified `client/keyword_rules.csv` (`src/keyword_router.py`).
- **V, Verified where we did not tune:** Scored on Validation (`results/val/keyword.json`): **23.1% misroutes** (363/1,571), **63 of 162 fraud misses**, 2/100 OOS auto-routed, 74.8% auto-routed, **Rs 69,910 / 1,000** (FAIL). Scored on Field Sample A (`results/field/a_keyword.json`): **26 of 90 fraud misses**, 11.5% misroutes, **Rs 151,078 / 1,000** (FAIL).
- **Alternatives eliminated:** Keeping the keyword router as-is (**Rs 69,910 / 1,000** on Val — nearly 6× costlier than all-human); routing everything to `HUMAN` (**Rs 12,000 / 1,000**, fails the ≥ 70% automation term).
- **E, Explain and record:** Empirically settles Client Claim #1 (*"about one message in five lands in the wrong queue"*: **23.1%**) and reveals that unguarded regex rules lose ~Rs 27.9 lakh/week at 40k msgs/week primarily via Rs 2,000 live-card fraud penalties. Proceed to calibrated ML.
- **What would change this decision:** Nothing — the keyword router fails 3 of 5 bank terms by an order of magnitude.

---

### DEC-003 Classical baseline architecture and Bayes-risk operating point (R4)

- **Date and owner:** Tue 8 Dec, Role 2 (Baseline and Operating-Point Owner). **Reviewed by:** Role 1, Role 3.
- **P, Partition:** `data/splits/train.csv` (8,002) + optional `data/oos_train.csv` (100); all hyperparameters ($C$), scalar temperature $T$, and operating-point thresholds tuned strictly on `data/splits/val.csv` (2,101).
- **R, Reference first:** Bank keyword router: **Rs 69,910 / 1,000**, 63/162 fraud misses, 23.1% misroutes (`results/val/keyword.json`).
- **O, One change:** Word (1,2) TF-IDF + Balanced 78-class Multinomial LR ($C=8.0$), temperature scaled ($T=0.5336$, ECE $0.211 \to 0.029$), 77-to-7 probability marginalization, and 4-stage Bayes-risk cascade ($\tau_{\text{main}}=0.72$, $\tau_{\text{fraud\_veto}}=0.006$, $\tau_{\text{fraud\_route}}=0.58$, $\tau_H=0.54$, $\tau_{\text{oos}}=0.07$): **Rs 2,806 / 1,000**, **0/162 fraud misses**, **5/100 OOS**, **1.8% misroutes** (31/1,713), **81.5% auto-routed** (`results/val/baseline_before.json`).
- **V, Verified where we did not tune:** Official Field Sample A (`results/field/a_baseline_before.json`, 360 CLINC150 messages): cuts cost from Rs 151,078 → **Rs 19,789 / 1,000** and fraud misses from 26/90 → **2/90** (still 1 above the 1/90 guide limit — addressed in `DEC-005`).
- **Alternatives eliminated (4 alternatives, all backed by `results/val/ablations.json`):**
  1. **Alt A — Direct 7-queue + OOS LR:** **Rs 4,428 / 1,000**, 1/162 fraud miss, 5/100 OOS, 2.35% misroutes, 77.1% auto (+Rs 1,622/1k worse; loses 77-intent entropy granularity).
  2. **Alt B — Pure 77-class `oos-threshold` (no `oos_train.csv`):** **Rs 2,968 / 1,000**, 0/162 fraud, **7/100 OOS** (thin safety margin vs 10% cliff), 80.3% auto (+Rs 162/1k worse).
  3. **Alt C — Unweighted 78-class LR:** **Rs 2,791 / 1,000** on skewed Val (Rs 15 edge only because Val inherits the 35–187 train skew; eliminated per Casanueva et al. to protect rare `FRAUD`/`CARDS` intents on the uniform 40/intent frozen test).
  4. **Alt D — Single symmetric threshold ($\tau=0.83$, no fraud veto or entropy/OOS gate):** **Rs 2,344 / 1,000** on Val, **6/100 OOS** (breaches our ≤ 5% validation safety buffer) and leaves zero Bayes-cost protection on the $p_{\text{FRAUD}} \ge 0.006$ / multi-intent tail where $E[\text{Cost}(q^*)] \gg \text{Rs } 12$.
- **E, Explain and record:** Adopt the 4-stage Bayes-risk cascade with Tier-1 validation safety buffers (`0` fraud misses, `≤ 5%` OOS). Saves **Rs 9,194 / 1,000** vs all-human (**Rs 3.68 lakh/week** at 40k msgs/week) and eliminates 4 weaker operating designs with numbers.
- **What would change this decision:** If frozen-test OOS auto-routing exceeds 30/300 or fraud misses exceed 4/240.

---

### DEC-004 PyTorch neural model design, stopping rule, and final model selection (R3)

- **Date and owner:** Tue 8 Dec, Role 3 (Neural Model Owner). **Reviewed by:** Role 2.
- **P, Partition:** Same fixed splits (`data/splits/train.csv` + `data/oos_train.csv` → `data/splits/val.csv`). Train-only unigram + top-bigram vocabulary (`models/vocab.json`: 1,424 unigrams + 4,931 bigrams = 6,357 tokens).
- **R, Reference first:** Single linear head `EmbeddingBag(mean) -> Linear(128, 78)` (Brief Page 11 baseline): best Epoch `8/13`, `val_loss = 0.6591`, 86.86% intent acc, **Rs 4,470 / 1,000**, 1/162 fraud miss, 9/100 OOS, 76.4% auto (`results/val/neural_ablations.json`).
- **O, One change:** `TriageEmbeddingBag` (Mean+Max `EmbeddingBag(128)` → `LayerNorm` → `Dropout(0.3)` → `Linear(128)` → `GELU` → `Dropout(0.3)` → `Linear(78)`) with `CrossEntropyLoss(label_smoothing=0.05)`, softened inverse-frequency class weights, `AdamW(lr=3e-3, weight_decay=1e-2)`, pre-declared stopping rule (`patience=5, min_delta=1e-4, max 50 epochs`), and independent validation calibration ($T_{\text{neural}}=0.7741$, $\tau_{\text{main}}=0.80$, $\tau_{\text{fraud\_veto}}=0.006$, $\tau_{\text{fraud\_route}}=0.78$, $\tau_H=0.54$, $\tau_{\text{oos}}=0.04$): best Epoch `26/31`, `val_loss = 0.5284`, 88.51% intent acc, **Rs 2,919 / 1,000**, **0/162 fraud misses**, **3/100 OOS**, **1.3% misroutes** (21/1,660), **79.0% auto** (`results/val/neural.json`, `results/val/neural_loss.csv`, `results/val/neural_loss.png`).
- **V, Verified where we did not tune:** Field Sample A (`results/field/a_neural.json`): **8 of 90 fraud misses**, 10.8% misroutes, 38.6% auto, **Rs 53,478 / 1,000** — substantially more fragile to out-of-domain phrasing (`freeze_account`) than subword TF-IDF + LR (`1/90` fraud misses, `Rs 13,800 / 1,000`).
- **Alternatives eliminated:**
  1. **Single linear head (Brief Page 11):** **Rs 4,470 / 1,000** (+Rs 1,551/1k costlier, 1 fraud miss, 9/100 OOS).
  2. **Stretch Packed `TriageBiLSTM` (masked mean+max pooling avoiding the Brief Page 11 padding trap):** Epoch `19/24`, `val_loss = 0.3952`, 89.25% intent acc, **Rs 2,498 / 1,000**, 0/162 fraud, 2/100 OOS, 82.2% auto (`models/neural_bilstm.pt`, `results/val/neural_ablations.json`). Strong stretch finding proving packed masked pooling works; kept as documented stretch ablation while keeping `TriageEmbeddingBag` as R3 core neural model for CPU speed and still selecting Stage 4 Classical Baseline (**Rs 2,412 / 1,000**) as production default.
- **E, Explain and record:** Ship `TriageEmbeddingBag` as System 3 (5/5 PASS on Val at Rs 2,919/1k), but keep Stage 4 Classical Baseline as the default production CLI model because it is **Rs 507 / 1,000 cheaper on Val** and **Rs 39,678 / 1,000 cheaper on Field Sample A** (1 vs 8 fraud misses).
- **What would change this decision:** If `TriageEmbeddingBag` outperforms Classical Baseline on the sealed frozen test or real human Field Sample B.

---

### DEC-005 Stage 4 controlled change from 30 audited errors: subword `char_wb (3,5)` + Train-only Ying & Thomas OOF noise down-weighting (R5)

- **Date and owner:** Tue 8 Dec, Role 2 & Role 4. **Reviewed by:** Role 1, Role 3.
- **P, Partition:** Same fixed `data/splits/train.csv` + `data/splits/val.csv`. Audited top-30 highest-confidence auto-routed misroutes of `baseline_before` (`docs/ERROR_SHEET.csv`): `5` `oos_as_banking`, `7` `map_disagreement`, `5` `unseen_word` (typos like `"transfering"`, hyphenated `"top-up"`, colloquial `"cash stations"`), `4` `label_noise`, `5` `two_queues`, `3` `two_requests`, `1` `too_short`.
- **R, Reference first:** Stage 2 Word-Only Baseline (`results/val/baseline_before.json`): **Rs 2,806 / 1,000**, 0/162 fraud, 5/100 OOS, 1.8% misroutes, 81.5% auto; Field Sample A (`results/field/a_baseline_before.json`): **2/90 fraud misses (FAIL)**, 9.1% misroutes, 39.7% auto, **Rs 19,789 / 1,000**.
- **O, One change (pre-registered hypothesis: reduce `unseen_word`, `oos_as_banking`, and `label_noise` misroutes on Val by ≥ 20% and cut Field A cost & fraud misses):** Add `char_wb (3,5)` TF-IDF `FeatureUnion` alongside word `(1,2)` TF-IDF + Train-only 5-fold Ying & Thomas Confident Learning noise down-weighting ($w=0.25$ on 108 suspected noisy Banking77 training rows; `C=6.0`, $T=0.5812$).
  - **Validation After (`results/val/baseline.json`, `results/val/baseline_after.json`):** **Rs 2,412 / 1,000** (**-Rs 394/1k**), **0/162 fraud**, **3/100 OOS** (-2), **1.4% misroutes** (25/1,762, -6 errors), **83.9% auto** (+2.4 pts), 77-intent acc `88.16% -> 90.50%`.
- **V, Verified where we did not tune:** Official Field Sample A (`results/field/a_baseline_after.json`, 360 unseen CLINC150 messages): fraud misses dropped **2/90 (FAIL) → 1/90 (PASS)**, misroutes dropped **9.1% → 8.3%**, automation rose **39.7% → 43.3%**, and cost fell **Rs 19,789 → Rs 13,800 / 1,000** (**-Rs 5,989/1k**). Field Sample B verification pending real human collection (`python -m src.evaluate --field-b`).
- **Alternatives eliminated:** Keeping word-only TF-IDF (`results/val/baseline_before.json`: Rs 2,806/1k Val, Rs 19,789/1k Field A); `char_wb` without OOF noise down-weighting (`results/val/ablations.json`: Rs 2,433/1k Val, 83.06% auto vs Rs 2,412/1k and 83.86% auto with OOF noise down-weighting).
- **E, Explain and record:** Adopt as production default (`models/baseline.joblib`, `configs/operating_point.json`). Saves an extra **Rs 15,760/week** on Validation and flips Field Sample A fraud safety from FAIL to PASS.
- **What would change this decision:** If real human Field Sample B (`results/field/b_baseline_after.json`) shows a fraud regression vs `b_baseline_before.json`.
