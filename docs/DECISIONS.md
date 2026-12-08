# Decision log

Write each decision on the day you take it, with the numbers that decided it. Each entry follows PROVE (our construction, from the brief). Never edit an old entry; new evidence opens a new entry that refers back to it.

## Index

| ID | Date | Decision in one line | Owner | Reviewed by |
|---|---|---|---|---|
| DEC-001 | Tue 8 Dec | Split: grouped by text, stratified by intent, 15% validation, seed 42, plus 100 oos_val | Adi | <reviewer> |
| DEC-002 | Tue 8 Dec | Keep repeats on one side, keep the one same-queue conflict, drop 26 rows seen in held-out sets | Adi | <reviewer> |
| DEC-003 | Tue 8 Dec | The bank's keyword router is the reference, not the product | Adi | <reviewer> |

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
