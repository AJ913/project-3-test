# Data audit

Owner: Role 1 (Data and Evaluation Owner). Produced by `client/build_data.py`, `src/data.py` (`data/splits/split_manifest.json`), `client/accept.py leaks`, and `src/error_analysis.py` (`results/val/oof_noise_audit.json`).

## 1. Sources and licences

| Source | Link you downloaded from | Licence | Rows you received | What the licence lets you do | How you will cite it |
|---|---|---|---|---|---|
| Banking77 train | `https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv` | CC BY 4.0 | 10,003 | Share and adapt for any purpose with attribution | Casanueva et al. (2020), NLP4ConvAI, arXiv:2003.04807 |
| Banking77 test | `https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv` | CC BY 4.0 | 3,080 | Share and adapt for any purpose with attribution | Casanueva et al. (2020), NLP4ConvAI, arXiv:2003.04807 |
| CLINC150 | `https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json` | CC BY 3.0 | 23,700 total (`oos_train` 100, `oos_val` 100, `oos_test` 1,000, `test` 4,500) | Share and adapt for any purpose with attribution | Larson et al. (2019), EMNLP-IJCNLP 2019 |

- **Did `client/build_data.py` report that every file matches the client's copy?** Yes — unmodified `python client/build_data.py` printed:
  - `frozen_test.csv  6f0c377fd64357ef...  matches the client's copy` (3,380 rows, IDs `T0001`–`T3380`)
  - `field_a.csv      cda57b14f72085f8...  matches the client's copy` (360 rows, IDs `A001`–`A360`)
- **Why the original source matters:** Third-party re-uploads (e.g., Kaggle mirrors) often carry `"Unknown"` licences and silent row/encoding edits that break legal compliance and SHA-256 reproducibility.

## 2. Counts and balance

### Queue distribution (Banking77 Train vs. Splits vs. Frozen Test)

| Queue | Intents | Raw B77 Train | `train.csv` (80%) | `val.csv` (20% + OOS) | `frozen_test.csv` (40/intent) | Uniform OOS Prior Bias ($N_q/77$) |
|---|---:|---:|---:|---:|---:|---:|
| `CHARGES` | 17 | 2,560 | 2,049 | 511 | 680 | 22.1% |
| `CARDS` | 21 | 2,390 | 1,910 | 480 | 840 | **27.3%** |
| `TRANSFERS` | 10 | 1,409 | 1,131 | 278 | 400 | 13.0% |
| `TOPUPS` | 9 | 1,188 | 948 | 240 | 360 | 11.7% |
| `ACCOUNT` | 9 | 1,013 | 813 | 200 | 360 | 11.7% |
| `FRAUD` | 6 | 799 | 637 | 162 | 240 | 7.8% |
| `CASH` | 5 | 644 | 514 | 130 | 200 | **6.5%** |
| `OUT_OF_SCOPE` | — | 0 | 0 (+100 `oos_train.csv` opt.) | 100 | 300 | — |
| **Total** | **77** | **10,003** | **8,002** | **2,101** | **3,380** | **100.0%** |

- **Smallest 5 intents in Banking77 train:** `contactless_not_working` (35), `virtual_card_not_working` (41), `card_acceptance` (59), `card_swallowed` (61), `lost_or_stolen_card` (82).
- **Largest 5 intents in Banking77 train:** `card_payment_fee_charged` (187), `direct_debit_payment_not_recognised` (182), `balance_not_updated_after_cheque_or_cash_deposit` (181), `wrong_amount_of_cash_received` (180), `cash_withdrawal_charge` (177).
- **Train vs. Frozen Test mix:** Training intents span a **5.3× skew** (35–187, median 127), whereas Banking77 test holds **exactly 40 messages per intent** (plus 300 `OUT_OF_SCOPE`). Because of this prior shift, unweighted classifiers under-predict rare intents (`contactless_not_working`, `lost_or_stolen_card`).
- **Smallest queue:** `CASH` (5 intents, 644 train msgs, 6.4% of in-scope train) followed by `FRAUD` (6 intents, 799 msgs, 8.0%). Small queues suffer lower recall under unweighted loss and lower prior mass under uniform OOS predictions (6.5% for `CASH` vs 27.3% for `CARDS`), motivating `class_weight="balanced"` and pre-summation 77-intent entropy $H_{\text{norm}}(p_{77})$.

## 3. Message length

Measured by `src/data.py` on all 10,003 Banking77 training messages (`data/splits/split_manifest.json`):
- **Shortest:** `2` words | **Median:** `10.0` words | **95th percentile:** `29.0` words | **Longest:** `79` words.
- **Five shortest messages (2 words each):** `"Cancel Transaction"` (`cancel_transfer`), `"passcode retrieval"` (`passcode_forgotten`), `"Lost password"` (`passcode_forgotten`), `"pending transaction?"` (`pending_card_payment`), `"Transfer declined."` (`declined_transfer`). Short ambiguous messages (`"pending transaction?"`) have elevated 77-intent entropy and safely defer to `HUMAN` when uncertain.
- **Five longest messages (70–79 words):** 4 of the 5 longest rows (`unable_to_verify_identity`, 70–79 words) are actually **bank help-doc/agent template replies** (*"Hearing back from us regarding your important verification results may take 10 minutes to one hour time..."*) rather than customer queries — a concrete data-quality artifact in Banking77; the fifth (78 words, `transfer_fee_charged`) is a detailed student-abroad fee question.
- **Handling extremes & empty input:** `src/predict.py` truncates cleanly at 2,000 characters (128 tokens for neural) so long inputs never crash, and immediately defers empty, whitespace-only, `< 2` alphabetic characters, or 100% OOV strings to `HUMAN` (`confidence: 0.0`).

## 4. Repeats and conflicts

- **Normalisation rule (matching `client/accept.py norm()`):** lowercase, replace every character outside `[a-z0-9 ]` with a space, collapse runs of whitespace, and strip leading/trailing spaces (`re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()`).
- **Repeats & conflicts in Banking77 train:** `0` exact text duplicates; **`31` normalized duplicate rows across `31` multi-row groups** (`24` repeated normalized strings inside `train.csv` after grouping). **`1` normalized duplicate group** carries two different intent labels (`0` cross-queue conflicts).
- **Decision (`DEC-001`):** Keep all 10,003 Banking77 rows intact (never drop data arbitrarily), group every normalized duplicate atomically using `StratifiedGroupKFold` so **0** normalized texts span Train and Val, and let Train-only OOF noise weighting handle noisy rows.

## 5. Overlaps between sets

Exact output of unmodified `python client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv`:

```text
Leak check: 8002 training rows, 2101 validation rows (text compared after lower-casing and removing punctuation)
-------------------------------------------------------------------------------------------------
Validation rows whose text also appears in training: 0   PASS
Rows of field_a.csv that appear in training: 0   PASS
Repeated texts inside training: 24   (for your data audit)
Training texts that also appear in the frozen test: 21   (decide what to do, and record it)
-------------------------------------------------------------------------------------------------
Leak check passed
```

- **Split construction (`src/data.py`):** 80/20 split (`StratifiedGroupKFold(n_splits=5, fold=0, shuffle=True, random_state=42)`), grouped on normalized text and stratified on all 77 intents (`train`: min/med/max = `28 / 101 / 149`; `val` in-scope: `7 / 26 / 38`), plus all 100 `data/oos_val.csv` (`OUT_OF_SCOPE`) rows appended to `val.csv`.
- **Training texts overlapping frozen test (`21` normalized strings):** These 21 punctuation/case variants exist naturally between upstream PolyAI `banking77_train.csv` and `banking77_test.csv` (`0` exact matches). Per `DEC-001`, we leave both `data/frozen_test.csv` and `data/splits/train.csv` unfiltered (never peeking at test text to drop training rows) and report this `21 / 3,380` (`0.62%`) upstream corpus overlap transparently.

## 6. A 50-message read for label quality

Using fixed `seed = 42` inside `src/error_analysis.py` (`results/val/oof_noise_audit.json`, `random_50_label_audit_seed42`), we drew 50 random rows from `data/splits/train.csv` alongside 5-fold Train-only OOF predictions (full Train OOF intent accuracy = **89.55%**, queue accuracy = **96.53%**, strict Confident Learning suspects = **134 / 8,002 [1.67%]**):
- **Intent-level disagreements / ambiguity in the 50-row sample:** **7 of 50 (14.0%)** — matching Ying & Thomas (2022)'s ~14% Banking77 label-noise finding:
  - `TR2212` (*"I transferred some money but it is not here yet"*, `transfer_not_received_by_recipient` vs `balance_not_updated_after_bank_transfer` — both `TRANSFERS`)
  - `TR3446` (*"Something is wrong with my top up and I can't see it"*, `topping_up_by_card` vs `pending_top_up` — both `TOPUPS`)
  - `TR3591` (*"My card has been compromised. I see a bunch of online shopping charges"*, `compromised_card` vs `cash_withdrawal_not_recognised` — both `FRAUD`)
  - `TR5208` (*"Who is giving me my money?"*, vague query labeled `verify_source_of_funds` [`ACCOUNT`] — the sole cross-queue disagreement in the 50-row draw)
  - `TR5861` (*"I was charge a fee that I wasn't told about"*, `transfer_fee_charged` vs `card_payment_fee_charged` — both `CHARGES`)
  - `TR6264` (*"I have left my card at my parents house. Can you send me a spare one..."*, `getting_spare_card` vs `card_delivery_estimate` — both `CARDS`)
  - `TR6833` (*"I added money but my top-up wasn't processed by the app."*, `top_up_failed` vs `pending_top_up` — both `TOPUPS`)
- **Implication for Client Claim #2 ("Vendor quoted 93% on 77 intents"):** When ~10–14% of training intents are ambiguous or noisy (and 6 of 7 sample disagreements stay inside the *same* queue), a single 77-intent accuracy figure hits a ~90–93% noise ceiling while hiding the only numbers that cost the bank money: OOS recall (`≤ 30/300`) and live-card fraud misses (`≤ 4/240`). *(Note: two team members should still record independent human agree/disagree marks on these 50 IDs during Stage 1 review.)*

## 7. What the data lacks for an Indian bank

Exact counts of 17 core Indian digital-banking terms across all **10,003** Banking77 training messages (`data/splits/split_manifest.json`):

| Term | Count in Banking77 Train | Term | Count in Banking77 Train |
|---|---:|---|---:|
| `upi` | **0** | `rupee` / `rupees` / `inr` | **0 / 0 / 0** |
| `imps` / `neft` / `rtgs` | **0 / 0 / 0** | `aadhaar` / `aadhar` / `pan` | **0 / 0 / 0** |
| `ifsc` | **0** | `kyc` / `otp` | **0 / 0** |
| `rupay` | **0** | `gpay` / `paytm` / `phonepe` | **0 / 0 / 0** |

- **Missing context:** Hinglish/code-mixed phrasing (*"paisa kat gaya"*, *"txn failed"*), Indian banking rails (`UPI`, `IMPS`, `NEFT`, `RuPay`, `Aadhaar e-KYC`), and live CRM state.
- **Field Sample B plan (Status: OPEN — awaiting real human collection by Wed 9 Dec):** No synthetic data is committed. Team members gather 40 genuine anonymized messages from friends/family outside the team into `data/field_b.csv` (using `data/field_b_template.csv`), two members label independently, and we run `python client/accept.py agree --file data/field_b.csv` and `python -m src.evaluate --field-b`. A fraud miss rate `> 1/N` or auto-route misroute rate `> 5%` on Field Sample B would trigger shadow-mode-only deployment pending Indian-domain fine-tuning.

## 8. Decisions taken from this audit

| Decision | Entry in `docs/DECISIONS.md` | Owner |
|---|---|---|
| Duplicate-grouped 77-intent split; keep upstream 21 test-norm overlaps unfiltered & documented | `DEC-001` | Role 1 |
| Replace bank keyword router after measuring 23.1% misroutes & Rs 69,910/1k cost | `DEC-002` | Role 1 |
| Hierarchical 77-to-7 marginalization + hybrid `oos_train` + balanced LR + 4-stage Bayes-risk cascade | `DEC-003` | Role 2 |
| Train-only Ying & Thomas OOF noise down-weighting + `char_wb (3,5)` FeatureUnion | `DEC-005` | Role 2 / Role 4 |
