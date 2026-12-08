# Data audit

Owner: Adi (AJ913), Data and Evaluation Owner. Stage 1 gate (Mon 7 Dec, 23:59 IST), completed Tue 8 Dec.

Every number below comes from `python src/audit.py` (saved in `results/audit.txt`), `python src/data.py` (`results/split_log.txt`) or `client/accept.py leaks` (`results/leak_check.txt`).

## 1. Sources and licences

| Source | Link you downloaded from | Licence | Rows you received | What the licence lets you do | How you will cite it |
|---|---|---|---|---|---|
| Banking77 train | https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv | CC BY 4.0 | 10,003 | Use, share and adapt, including commercially, with attribution | Casanueva et al. (2020), README "Data sources" |
| Banking77 test | https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv | CC BY 4.0 | 3,080 | Same | Same |
| CLINC150 | https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json | CC BY 3.0 | data_full.json; we use oos_train 100, oos_val 100, 300 of oos_test, and 360 test messages of 12 intents | Use, share and adapt with attribution | Larson et al. (2019), README "Data sources" |

- `client/build_data.py` printed "matches the client's copy" for both `frozen_test.csv` and `field_a.csv` (3,380 and 360 rows).
- The source matters for two reasons: the Kaggle copies carry an "Unknown" licence, so we could not show the bank we may use them; and a copy can differ by a row or an encoding, which would change the frozen test's SHA-256 and make our numbers incomparable with every other team's.

## 2. Counts and balance

- **Per intent (train):** min 35, median 127, max 187.
  - Smallest five: contactless_not_working 35, virtual_card_not_working 41, card_acceptance 59, card_swallowed 61, lost_or_stolen_card 82.
  - Largest five: card_payment_fee_charged 187, direct_debit_payment_not_recognised 182, balance_not_updated_after_cheque_or_cash_deposit 181, wrong_amount_of_cash_received 180, cash_withdrawal_charge 177.
- **Per queue, train against frozen test:**

| Queue | Intents | Train | Train % | Frozen test | Frozen % |
|---|---|---|---|---|---|
| FRAUD | 6 | 799 | 8.0% | 240 | 7.1% |
| CARDS | 21 | 2,390 | 23.9% | 840 | 24.9% |
| CHARGES | 17 | 2,560 | 25.6% | 680 | 20.1% |
| TRANSFERS | 10 | 1,409 | 14.1% | 400 | 11.8% |
| TOPUPS | 9 | 1,188 | 11.9% | 360 | 10.7% |
| ACCOUNT | 9 | 1,013 | 10.1% | 360 | 10.7% |
| CASH | 5 | 644 | 6.4% | 200 | 5.9% |
| OUT_OF_SCOPE | 0 | 0 | 0% | 300 | 8.9% |

- The mixes differ because the test file has exactly 40 messages per intent, so a queue's share there follows its number of intents, while training follows how many messages were collected per intent. The frozen test also has 8.9% out-of-scope messages, which training lacks entirely.
- **Smallest queue:** CASH (644, 6.4%). FRAUD is next (799) and is the one that matters. A small class usually loses recall: the model leans towards bigger neighbours, here CARDS and CHARGES, which is exactly the costly error. Two of the five smallest intents (lost_or_stolen_card 82) sit in FRAUD.

## 3. Message length

- Words per message (train): min 2, median 10, 95th percentile 29, max 79, mean 11.9.
- **Shortest:** "Cancel Transaction", "passcode retrieval", "Lost password", "pending transaction?", "Transfer declined." Two-word messages are ambiguous ("Cancel Transaction" could be a card payment or a transfer); the system should only auto-route them when its confidence clears the threshold, otherwise HUMAN.
- **Longest:** four of the five are unable_to_verify_identity messages that read like the bank's own reply ("You will hear back from us about your verification results in 10 minutes…"), 70 to 79 words; one is a 78-word transfer_fee_charged story from a student abroad. Long messages are rare (5% over 29 words) and TF-IDF handles them; the template-like ones are a label-quality warning, not a length problem.
- **Empty message:** no row is empty. Our predict command will send empty or whitespace-only input straight to HUMAN before any model runs (PRD guardrail 1).

## 4. Repeats and conflicts

- **Normalisation rule (same as `client/accept.py`):** lower-case; replace every character that is not a-z, 0-9 or space with a space; collapse runs of spaces; strip. Implemented once in `src/text.py`.
- **Repeats:** 9,972 distinct normalised texts among 10,003 rows; 31 texts repeat, giving 31 extra rows. After the split, 27 repeated rows remain inside training (`results/leak_check.txt`).
- **Conflicts:** one text has two intents: "has my top up gone through" is labelled both pending_top_up and top_up_reverted. Both map to TOPUPS, so no conflict crosses a queue.
- **Decision (DEC-002):** keep repeats, but group them so every copy of a text sits on the same side of the split; keep the single conflict, since both labels give the same queue and dropping it changes nothing the bank scores.

## 5. Overlaps between sets

```
Leak check: 8482 training rows, 1595 validation rows (text compared after lower-casing and removing punctuation)
-------------------------------------------------------------------------------------------------
Validation rows whose text also appears in training: 0   PASS
Rows of field_a.csv that appear in training: 0   PASS
Repeated texts inside training: 27   (for your data audit)
Training texts that also appear in the frozen test: 0   (decide what to do, and record it)
-------------------------------------------------------------------------------------------------
Leak check passed
```

- **How the split was built (`src/data.py`, DEC-001):** apply the official map; drop Banking77 train rows whose normalised text appears in the frozen test, field sample A, field sample B (when it exists) or `oos_val.csv`; group the rest by normalised text; for each of the 77 intents, shuffle its groups with seed 42 and put 15% of them in validation; add the 100 CLINC150 `oos_val` messages to validation. Result: train 8,482, validation 1,595 (1,495 Banking77 across all 77 intents + 100 out of scope). `oos_train.csv` is not in training yet; adding it is a Stage 2 alternative.
- **Train text in the frozen test:** before the split, 26 Banking77 train rows had a normalised text that also appears in a held-out set (`results/split_log.txt`). We dropped them from both train and validation, so 0 training texts appear in the frozen test. Reported here and in DEC-002; the cost is 0.26% of the training data.

## 6. A 50-message read for label quality

- Sample: 50 rows of `data/splits/train.csv`, drawn with `random.Random(42).sample` in `src/audit.py`; the list is in `results/audit.txt` and the marks in `docs/label_read.csv`.
- Reader 1 (first pass, to be confirmed by Adi): 43 agree, 6 unsure, 1 disagree with the intent.
  - Disagree: TR03658 "my top up isnt there yet where do i find it" is labelled topping_up_by_card but reads as pending_top_up. Both map to TOPUPS, so the queue is still right.
  - Unsure, and the queue is in doubt: TR01825 "Help me cancel a transaction" (cancel_transfer, TRANSFERS; could be a card payment, CHARGES); TR02287 "I do not know where the transaction is" (TRANSFERS); TR08280 "use my Apple Watch to top up my google pay" (CARDS; could be TOPUPS); TR04742 "What does the decline message mean" (declined_transfer; could be a declined card, CARDS).
  - Unsure, queue fine: TR06874 "Where do you export the cards to?", TR06925 "Can I revive a physical card".
- Reader 2: open, Adi to mark independently by Wed 9 Dec.
- **Ceiling:** at intent level, 1 clear error and 6 doubtful in 50 means 2% to 14% of labels may be wrong, so no model could honestly claim much above 86% to 98% intent accuracy. At queue level only 4 of 50 (8%) are in doubt. A vendor's single "93% on 77 intents" sits inside that noise band and tells the bank nothing about the cost that matters here, fraud left in the wrong queue.

## 7. What the data lacks for an Indian bank

- Counts in Banking77 train (rows containing the term): UPI 0, rupee 0, Rs 0, INR 0, ₹ 0, KYC 0, Aadhaar 0, PAN card 0, Paytm/GPay/PhonePe 0, NEFT 0, IMPS 0, RTGS 0, IFSC 0, OTP 0, lakh 0, crore 0, Hinglish words (hai, nahi, kya, paisa) 0. Against that: GBP 66, UK 61, pound 43, SEPA 23, dollar 11.
- Missing kinds of request: UPI payment failed but money debited; KYC and Aadhaar or PAN linking; OTP not received; NEFT/IMPS transfer stuck; SIM-swap or OTP-sharing fraud; messages mixing Hindi and English.
- **How field sample B tests it:** we brief writers to use their own Indian wording. A worrying result is any fraud message on B auto-routed outside FRAUD, or an auto-route share more than 15 points below validation.

## 8. Decisions taken from this audit

| Decision | Entry in `docs/DECISIONS.md` | Owner |
|---|---|---|
| Split: grouped by normalised text, stratified by intent, 15% to validation, seed 42, plus oos_val | DEC-001 | Adi |
| Keep repeats on one side, keep the one same-queue conflict, drop the 26 rows that also appear in held-out sets | DEC-002 | Adi |
| Keyword router is the reference, not the product; claim 1 roughly confirmed | DEC-003 | Adi |
