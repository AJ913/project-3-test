# Decision log

Write each decision on the day you take it, with the numbers that decided it. Each entry follows PROVE (our construction, from the brief). Never edit an old entry; new evidence opens a new entry that refers back to it.

## Index

| ID | Date | Decision in one line | Owner | Reviewed by |
|---|---|---|---|---|
| DEC-001 | Tue 8 Dec | Split: grouped by text, stratified by intent, 15% validation, seed 42, plus 100 oos_val | Adi | <reviewer> |
| DEC-002 | Tue 8 Dec | Keep repeats on one side, keep the one same-queue conflict, drop 26 rows seen in held-out sets | Adi | <reviewer> |
| DEC-003 | Tue 8 Dec | The bank's keyword router is the reference, not the product | Adi | <reviewer> |
| DEC-004 | Tue 8 Dec | Baseline operating point: threshold 0.50 plus a fraud rule at 0.05 | Adi | <reviewer> |
| DEC-005 | Tue 8 Dec | Baseline model: 77 intents plus out of scope, words and word pairs | Adi | <reviewer> |

### DEC-001 Fix the validation split before any model

- **Date and owner:** Tue 8 Dec 2026, Adi. **Reviewed by:** <name>, in pull request <#n>.
- **P, Partition:** `data/splits/train.csv` (8,482 rows) and `data/splits/val.csv` (1,595 rows: 1,495 Banking77 across all 77 intents + 100 CLINC150 out of scope), built by `python src/data.py`, seed 42.
- **R, Reference first:** a plain random 15% split with no grouping could put copies of the same text on both sides (31 texts repeat in Banking77 train), and `accept.py leaks` would fail.
- **O, One change:** group by normalised text and stratify by intent. `accept.py leaks` passes: 0 validation rows in training, 0 field A rows in training, 0 training texts in the frozen test (`results/leak_check.txt`).
- **V, Verified where we did not tune:** the leak check also covers field sample A, and will cover field sample B once `data/field_b.csv` exists (re-run `src/data.py` then; it only drops rows, never moves them).
- **Alternatives eliminated:** 10% validation: about 80 fraud messages, so the scaled fraud limit (4 of 240) rounds to 1 and one message swings the verdict, and the smallest intent (35 rows) gets 3 or 4 validation rows; 20% validation: about 160 fraud messages but 20% less training data for the two smallest fraud intents (lost_or_stolen_card 82 rows); unstratified random split: small intents can get 0 to 1 validation rows by chance. 15% gives 119 fraud messages and at least 5 rows for every intent.
- **E, Explain and record:** keep this split for every system. It is frozen after the Stage 2 gate (R1).
- **What would change this decision:** none after Tue 8 Dec 23:59 IST; before that, a failing leak check once field sample B is added.

### DEC-002 Repeats, conflicts and texts shared with held-out sets

- **Date and owner:** Tue 8 Dec 2026, Adi. **Reviewed by:** <name>, in pull request <#n>.
- **P, Partition:** Banking77 train before the split (10,003 rows), `results/audit.txt`.
- **R, Reference first:** 31 repeated texts (31 extra rows); 1 text with two intents ("has my top up gone through": pending_top_up and top_up_reverted, both TOPUPS); 26 rows whose normalised text also appears in the frozen test, field sample A or oos_val (`results/split_log.txt`).
- **O, One change:** keep repeats but on one side of the split; keep the conflict; drop the 26 shared rows.
- **V, Verified where we did not tune:** leak check reports 0 training texts in the frozen test and 0 in field A.
- **Alternatives eliminated:** drop all repeats (removes 31 rows, 0.3%, for no gain, since grouping already stops leakage); drop the conflicting text (its queue is the same either way, so the bank's scorer cannot see it); keep the 26 shared rows and report them (the frozen-test numbers would then partly measure memory, on 26 of 3,380 messages, 0.8%).
- **E, Explain and record:** we lose 0.26% of training data and gain a frozen test that is clean by construction.
- **What would change this decision:** a conflict that crosses queues; none exists today.

### DEC-003 The keyword router is the reference, not the product

- **Date and owner:** Tue 8 Dec 2026, Adi. **Reviewed by:** <name>, in pull request <#n>.
- **P, Partition:** `data/splits/val.csv` (DEC-001).
- **R, Reference first:** `src/keyword_router.py` implements `client/keyword_rules.csv` exactly: ordered rules, case-insensitive, first match wins, no match means HUMAN. On validation (`results/val/keyword.json`): fraud missed 43 of 119 (limit 1); out of scope auto-routed 2 of 100 (pass); misroutes 269 of 1,168 auto-routed (23.0%, limit 3%); auto-routed 73.2% (pass); cost Rs 63,877 per 1,000 (limit below Rs 12,000).
- **O, One change:** none; this is the reference every model must beat.
- **V, Verified where we did not tune:** field sample A (`results/field/a_keyword.json`): fraud missed 26 of 90, misroutes 11.5%, auto-routed 72.5%, Rs 151,078 per 1,000.
- **What it says about the client's claims:** claim 1 ("one message in five lands in the wrong queue") is roughly right: 269 of 1,595 validation messages (16.9%) and 23.0% of auto-routed ones land in a wrong queue. Where fraud goes wrong: cash_withdrawal_not_recognised to CASH 16 (the fraud rule does not match wording such as "I did not make", "I didn't do it" or "I don't remember", so the CASH rule catches "withdraw"), compromised_card to CARDS 7, lost_or_stolen_card to CARDS 6, card or direct-debit payments not recognised to CARDS or CHARGES 12.
- **Alternatives eliminated:** ship the router as is (Rs 63,877 per 1,000, 5.3 times today's all-human cost); reorder the rules (rule 1 is already FRAUD; the misses are words the rule never lists, so order cannot fix them); hand-write more rules (no evidence yet, and the client asked for a model).
- **E, Explain and record:** the router fails three of five terms, and the fraud term by 42 messages. Each missed fraud message costs Rs 2,040, so fraud misses are 84% of its cost (43 × Rs 2,000 = Rs 86,000 of about Rs 1,01,884 on 1,595 messages).
- **What would change this decision:** nothing about the router; the question moves to whether a model can keep fraud missed at 0 to 1 while auto-routing 70%.

### DEC-004 Baseline operating point: threshold 0.50 and a fraud rule at 0.05

- **Date and owner:** Tue 8 Dec 2026, Adi. **Reviewed by:** <name>, in pull request <#n>.
- **P, Partition:** `data/splits/val.csv` (DEC-001), unchanged since Stage 1. No frozen-test run has been made (`results/test_runs.log` does not exist).
- **R, Reference first:** keyword router, Rs 63,877 per 1,000 and 43 of 119 fraud missed (`results/val/keyword.json`).
- **O, One change:** the decision rule in `src/baseline.py` `decide()`, with settings in `config/operating_point.json`:
  1. no known word, or OUT_OF_SCOPE is the top class: HUMAN;
  2. FRAUD on top: route to FRAUD if its probability is at least 0.50, otherwise HUMAN;
  3. any other queue on top but FRAUD probability at least 0.05: HUMAN (fraud doubt never waits in another queue);
  4. otherwise route to the top queue if its probability is at least 0.50, otherwise HUMAN.
- **Result** (`results/val/baseline.json`, written by `accept.py score`): fraud missed 0 of 119; out of scope auto-routed 4 of 100; misroutes 17 of 1,289 (1.3%); auto-routed 80.8%; **Rs 2,729 per 1,000**. All five terms pass, and all four validation targets in the PRD are met.
- **How it was chosen:** `python src/sweep.py baseline` tries 14 thresholds (0.30 to 0.95) times 6 fraud thresholds (0.05 to 0.30, and none) = 84 points (`results/val/baseline_sweep.csv`); `python src/chart.py baseline` draws `results/baseline_tradeoff.png`.
- **Alternatives eliminated, each scored by `accept.py`:**
  1. **No fraud rule, threshold 0.70** (`results/val/baseline_no_fraud_rule_t070.json`): fraud missed 0, but auto-routed only 72.6%, 2.6 points above the client's floor, and Rs 3,488 per 1,000 (Rs 759 more). Without the rule, fraud missed is 1 to 8 at every threshold below 0.70 (sweep), so the safety rests on one threshold.
  2. **Lowest cost, fraud rule 0.20, threshold 0.55** (`results/val/baseline_min_cost_f020_t055.json`): Rs 2,513 per 1,000 (Rs 216 cheaper) and 82.2% auto-routed, but fragile: one step down to threshold 0.50 already misses 1 fraud message (sweep), using up the whole validation limit. One missed fraud message costs Rs 2,040, about ten times the saving per 1,000.
  3. **Most automation, fraud rule 0.05, threshold 0.30** (`results/val/baseline_max_auto_f005_t030.json`): 85.5% auto-routed, but 13 of 100 out-of-scope messages auto-routed (limit 10) and misroutes 2.9%, right at the 3% limit. Fails a term.
  4. **Threshold 0.45, fraud rule 0.05** (sweep): Rs 2,686, but 5 out-of-scope auto-routed and misroutes 1.6%, with less margin than 0.50 for Rs 43 of saving.
- **Why the chosen point:** with the fraud rule at 0.05, fraud missed is 0 at every threshold from 0.30 to 0.95 (sweep), so the fraud term no longer depends on the threshold; 0.50 sits in the flat bottom of the cost curve (Rs 2,648 to 2,806 between 0.35 and 0.55) with the most margin on out of scope and misroutes.
- **V, Verified where we did not tune:** field sample A (`results/field/a_baseline.json`): fraud missed 0 of 90 and Rs 8,711 per 1,000, but only 36.7% auto-routed and 7.6% misroutes. CLINC150 writers word things differently, so the model is far less confident on them; this is the first evidence against the client's third claim.
- **E, Explain and record:** ship-candidate operating point for the baseline: Rs 2,729 per 1,000 against Rs 12,000 today (all human) and Rs 63,877 for the keyword router, with no fraud left in a wrong queue.
- **What would change this decision:** a fraud message missed on field sample B; or the neural model reaching the same fraud and out-of-scope numbers at a lower cost on validation (at its own threshold).

### DEC-005 Baseline model: 77 intents plus out of scope, words and word pairs

- **Date and owner:** Tue 8 Dec 2026, Adi. **Reviewed by:** <name>, in pull request <#n>.
- **P, Partition:** `data/splits/val.csv`; every variant scored at the DEC-004 operating point by `python src/ablate.py` and `accept.py score`.
- **R, Reference first:** chosen model (`src/settings.py` BASELINE): TF-IDF on words and word pairs, sublinear tf, logistic regression C = 10, trained on 77 intents plus the 100 `oos_train` messages as an out-of-scope class; queue probability = sum over its intents. Rs 2,729, fraud missed 0, out of scope 4, misroutes 1.3%, auto 80.8% (`results/val/baseline.json`).
- **Alternatives eliminated:**
  1. **Train on the 7 queues directly** (`results/val/baseline_queues.json`): fraud missed 2 of 119, out of scope 14 of 100, misroutes 3.3%, Rs 5,076. Fails three terms at this threshold; its probabilities are more confident, so it would need its own threshold, but it already loses on fraud.
  2. **No out-of-scope training messages** (`results/val/baseline_no_oos.json`): out of scope 5 of 100, misroutes 1.4%, Rs 2,739. Slightly worse on every term, so the 100 `oos_train` messages stay.
  3. **Single words only** (`results/val/baseline_unigram.json`): Rs 2,362 (Rs 367 cheaper) and 84.7% auto-routed, but out of scope auto-routed rises to 7 of 100 and misroutes to 1.6%. We keep word pairs because the PRD target is at most 5 out of scope, and pairs such as "not recognised" carry the fraud meaning.
- **E, Explain and record:** keep the intent model with word pairs and out-of-scope training. Unigrams are a candidate to revisit at Stage 4 if the error sheet shows out-of-scope is not the costly error.
- **What would change this decision:** the error sheet (R5) showing that word pairs cause the costliest misroutes.
