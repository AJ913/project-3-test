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
| DEC-006 | Tue 8 Dec | Neural model and stopping rule: mean of embeddings, patience 5, kept epoch 11 | Adi | <reviewer> |
| DEC-007 | Tue 8 Dec | Neural operating point: threshold 0.92 plus the fraud rule at 0.05 | Adi | <reviewer> |
| DEC-008 | Tue 8 Dec | The baseline stays the ship candidate over the neural model | Adi | <reviewer> |
| DEC-009 | Tue 8 Dec | Keep both embedding layers: nn.EmbeddingBag and our own, in separate files | Adi | <reviewer> |
| DEC-010 | Tue 8 Dec | The one change from the error sheet: weight out-of-scope training 5x. It did not help; keep v1 | Adi | <reviewer> |
| DEC-011 | Wed 9 Dec | Do not remove stopwords: it costs money and leaks fraud on field sample A | Adi | <reviewer> |
| DEC-012 | Wed 9 Dec | A stopword list may never contain negations or fraud signal words; full list dropped | Adi | <reviewer> |
| DEC-013 | Wed 9 Dec | Stopword versions of all three models kept alongside; the shipped models stay without stopword removal | Adi | <reviewer> |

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

### DEC-006 Neural model and stopping rule

- **Date and owner:** Tue 8 Dec 2026, Adi. **Reviewed by:** <name>, in pull request <#n>.
- **P, Partition:** trained on `data/splits/train.csv` plus `data/oos_train.csv`; validation loss on `data/splits/val.csv`. Seed 42; retraining gives a byte-identical `models/neural_v1.pt`.
- **Model (`src/neural.py`):** words from the normalisation rule in `src/text.py`; vocabulary of every training word; `nn.EmbeddingBag(V, 64, mode="mean")`; one linear layer to 78 classes (77 intents + out of scope); cross-entropy; Adam, learning rate 0.005, batch 64. Queue probability = sum over its intents, as for the baseline.
- **Stopping rule, written in `src/settings.py` before the first run:** keep the weights of the epoch with the lowest validation loss; stop when validation loss has not improved for 5 epochs in a row, or at 60 epochs.
- **Result (`results/neural_loss.csv`, `results/neural_loss.png`):** validation loss fell from 2.50 to its lowest, 0.629, at epoch 11, while training loss kept falling to 0.058 at epoch 16; validation loss rose for 5 epochs after epoch 11 (0.634 to 0.654), so training stopped at epoch 16 and epoch 11 was kept. The gap between the curves after epoch 8 is the overfitting shape in the brief.
- **Alternatives not taken this week:** an LSTM (the brief's stretch; word order is unlikely to help on 10-word messages and it would need its own threshold); a larger embedding (more parameters for 8,582 messages would widen the overfitting gap).
- **What would change this decision:** a validation loss below 0.629 from a variant scored the same way.

### DEC-007 Neural operating point: threshold 0.92 and the fraud rule at 0.05

- **Date and owner:** Tue 8 Dec 2026, Adi. **Reviewed by:** <name>, in pull request <#n>.
- **P, Partition:** `data/splits/val.csv`; sweep of 22 thresholds by 8 fraud thresholds = 176 points (`results/val/neural_sweep.csv`, chart `results/neural_tradeoff.png`). The baseline's 0.50 was not reused, because confidence belongs to the model that produced it.
- **Result** (`results/val/neural.json`): fraud missed 0 of 119; out of scope auto-routed 8 of 100; misroutes 15 of 1,191 (1.3%); auto-routed 74.7%; Rs 3,416 per 1,000. All five terms pass, with thin margins on out of scope (2 messages) and automation (4.7 points).
- **Alternatives eliminated, each scored by `accept.py`:**
  1. **Baseline's threshold 0.50** (`results/val/neural_t050_like_baseline.json`): 41 of 100 out of scope auto-routed and 1 fraud missed. The neural model is far more confident than the baseline, so 0.50 means something different for it.
  2. **0.85** (`results/val/neural_t085.json`): 1 fraud missed, 13 of 100 out of scope. Fails two terms.
  3. **0.90** (`results/val/neural_t090.json`): Rs 3,305 and 76.4% auto-routed, but 11 of 100 out of scope (limit 10). Fails.
  4. **0.95** (`results/val/neural_t095.json`): 5 of 100 out of scope, but only 68.9% auto-routed (floor 70%). Fails.
- **Sweep grid widened:** the neural model's useful thresholds sit above 0.90, so `src/sweep.py` now also tries 0.91 to 0.99 and fraud thresholds 0.01 and 0.02 (176 points). The baseline sweep was rerun on the wider grid; its chosen point and `results/val/baseline.json` are unchanged (DEC-004 stands).
- **E, Explain and record:** 0.92 is the only region where every term passes (0.91 to 0.93 in the sweep); it is the neural model's operating point for the comparison.
- **What would change this decision:** a neural variant with better calibration on out-of-scope messages.

### DEC-008 The baseline stays the ship candidate

- **Date and owner:** Tue 8 Dec 2026, Adi. **Reviewed by:** <name>, in pull request <#n>.
- **Comparison on validation, each at its own operating point:**

| System | Fraud missed (of 119) | Out of scope auto (of 100) | Misroutes | Auto-routed | Cost per 1,000 | File |
|---|---|---|---|---|---|---|
| Keyword router | 43 | 2 | 23.0% | 73.2% | Rs 63,877 | `results/val/keyword.json` |
| Baseline, 0.50 + fraud 0.05 | 0 | 4 | 1.3% | 80.8% | Rs 2,729 | `results/val/baseline.json` |
| Neural, 0.92 + fraud 0.05 | 0 | 8 | 1.3% | 74.7% | Rs 3,416 | `results/val/neural.json` |

- **V, Verified where we did not tune, field sample A:** baseline 0 of 90 fraud missed, 36.7% auto-routed, Rs 8,711 (`results/field/a_baseline.json`); neural **4 of 90 fraud missed**, 37.2% auto-routed, Rs 30,867 (`results/field/a_neural.json`). The neural model sent "please stop my account" and "i want my account locked out" to ACCOUNT at 0.98 to 1.00 confidence, and "how to report a lost card" twice to CARDS at 0.96. Its confidence is high even when it is wrong, so the fraud rule never fires.
- **E, Explain and record:** the baseline is cheaper by Rs 687 per 1,000 on validation, auto-routes 6.1 points more, auto-routes half as many out-of-scope messages, and is the only one of the two that kept every fraud message safe on field sample A. It stays the ship candidate. The neural model is still frozen and tested at Stage 4 as the brief requires.
- **What would change this decision:** field sample B showing the baseline missing fraud that the neural model catches.

### DEC-009 Keep both embedding layers: nn.EmbeddingBag and our own hand-written one

- **Date and owner:** Tue 8 Dec 2026, Adi. **Reviewed by:** <name>, in pull request <#n>.
- **O, One change:** `src/neural_own.py` replaces `nn.EmbeddingBag(V, 64, mode="mean")` with `OwnMeanEmbedding`: a learned table `nn.Parameter(torch.randn(V, 64))`, a row lookup per word, and the mean per message built with `index_add`. Everything else (vocabulary, seed, optimiser, stopping rule, decision rule) is shared with `src/neural.py`, which is unchanged.
- **Check:** on the same weights and input the two layers give the same output (`torch.allclose` is true).
- **Result:** identical training run, best validation loss 0.629 at epoch 11, stopped at 16 (`results/neural_own_loss.csv`); the 176-point sweep is identical, so the same operating point 0.92 + fraud 0.05 is chosen; validation Rs 3,416, fraud missed 0 of 119, out of scope 8 of 100 (`results/val/neural_own.json`); field sample A 4 of 90 fraud missed (`results/field/a_neural_own.json`).
- **E, Explain and record:** both are kept: `neural` (library layer) is the official neural system for the freeze; `neural_own` shows we can build the embedding ourselves and explain every line. Same numbers means DEC-007 and DEC-008 stand.
- **What would change this decision:** none; a change to the layer (for example weighting words by TF-IDF instead of a plain mean) would be a new entry.

### DEC-010 The one change from the error sheet: weight out-of-scope training messages 5 times

- **Date and owner:** Tue 8 Dec 2026, Adi. **Reviewed by:** <name>, in pull request <#n>.
- **The 30 rows (`docs/ERROR_SHEET.csv`), rule written before reading:** all 17 auto-routed misroutes of the baseline at its operating point; then the neural model's misroutes at its operating point not already listed (6); then the most confident misroutes of the baseline at threshold 0.30 (the "most automation" alternative of DEC-004) not already listed (7), to reach 30. The `note` column names each row's source.
- **Tag counts:** two_queues 10, oos_as_banking 10, map_disagreement 2, too_short 2, other 2, two_requests 1, unseen_word 1, negation 1, label_noise 1. **fraud_signal_missed: 0.**
- **Pricing:** each misroute costs Rs 40; no tag hides a fraud message (Rs 2,040). two_queues rows follow the official map (for example ATM fees are CHARGES), so they call for change requests to the bank, not a model change. oos_as_banking is the costliest tag we can act on: it also eats the margin on the out-of-scope term, which is the tightest on the frozen test (limit 30 of 300).
- **Prediction, written before the run:** weighting each of the 100 `oos_train` messages 5 times in training (`src/settings.py` BASELINE_V2, `python src/baseline.py train --v2`) would cut out-of-scope messages auto-routed on validation from 4 to at most 2 of 100, keep fraud missed at 0, and keep cost within Rs 100 of Rs 2,729. Same operating point (0.50, fraud 0.05), so only one thing changes.
- **Result:** validation (`results/val/baseline_v2.json`): out of scope auto-routed **4 of 100, unchanged**; fraud missed 0; misroutes 18 of 1,290 (1.4%, one more); auto-routed 80.9%; Rs 2,746 (Rs 17 more). Field sample A (`results/field/a_baseline_v2.json`): fraud missed 0 of 90; auto-routed 37.5% (from 36.7%); misroutes 8.1% (from 7.6%); Rs 8,722 (from Rs 8,711).
- **Why it did not move:** the 4 out-of-scope messages the baseline auto-routes ("where do eggs come from", "where do black holes come from", "how many countries are democracies", a jobs question) share words with banking intents ("where ... come from" with source of funds, "countries" with country support). More weight on 100 generic examples does not teach the model those specific phrasings; it needs more varied out-of-scope training text, which we do not have.
- **E, Explain and record:** the prediction failed, and we keep baseline v1 (`models/baseline.pkl`, `results/val/baseline.json`) for the freeze. This is recorded as evidence, as the error-tag guide asks.
- **What would change this decision:** more out-of-scope training data from a source other than the test sets; or field sample B showing out-of-scope messages are common in this bank's inbox.
- **Also noted for the README limitations:** the fraud rule sends 52 validation messages to a person that the baseline would otherwise auto-route (50 correctly). At Rs 12 each that costs about Rs 376 per 1,000; it keeps 2 fraud messages out of wrong queues (Rs 4,080). The rule pays for itself.

### DEC-011 Do not remove stopwords

- **Date and owner:** Wed 9 Dec 2026, Adi. **Reviewed by:** <name>, in pull request <#n>.
- **P, Partition:** `data/splits/val.csv`; field sample A as the check where we did not tune.
- **R, Reference first:** baseline v1, no stopword removal: Rs 2,729, fraud missed 0 of 119, misroutes 1.3% (`results/val/baseline.json`); field A fraud missed 0 of 90 (`results/field/a_baseline.json`).
- **O, One change:** remove stopwords before TF-IDF (`src/stopwords.py`), everything else equal, same operating point. Two lists: **full**, scikit-learn's 318-word English list, which deletes "not", "no", "never"; and **safe**, the same list keeping negations and "i", "me", "my". Example: "There is a payment on my card that I did not make" becomes "payment card did make" (full) or "payment my card i did not make" (safe).
- **Results:**

| Variant | Val fraud missed | Val misroutes | Val cost per 1,000 | Field A fraud missed (of 90) | Field A cost per 1,000 | Files |
|---|---|---|---|---|---|---|
| No stopword removal (v1) | 0 | 1.3% | Rs 2,729 | 0 | Rs 8,711 | `results/val/baseline.json`, `results/field/a_baseline.json` |
| Full list | **1** | 1.9% | Rs 4,241 | **6** | Rs 42,222 | `results/val/baseline_stop_full.json`, `results/field/a_baseline_stop_full.json` |
| Safe list | 0 | 2.3% | Rs 3,039 | **4** | Rs 31,889 | `results/val/baseline_stop_safe.json`, `results/field/a_baseline_stop_safe.json` |

- **Why:** the full list deletes the negation that makes "I did not make this" a fraud message. Even the safe list removes short words ("on", "it", "this", "how", "where") that TF-IDF's word pairs use ("on my", "how do"); without them, field A messages lose context and the model guesses more confidently and more wrongly. TF-IDF already gives words found everywhere a near-zero weight, so removing them gains nothing.
- **E, Explain and record:** keep every word. Stopword removal is kept in `src/stopwords.py` as a documented, reproducible alternative, not used by any shipped model.
- **What would change this decision:** none expected; a list built from this data (for example words with near-zero TF-IDF weight in every class) would be a new entry.

### DEC-012 A stopword list may never contain negations or fraud signal words

- **Date and owner:** Wed 9 Dec 2026, Adi. **Reviewed by:** <name>, in pull request <#n>.
- **Decision:** any stopword list in this project is scikit-learn's English list minus 29 protected words (`NEVER_REMOVE` in `src/stopwords.py`): negations (not, no, never, nor, none, nothing, nobody, nowhere, neither, cannot, cant, dont, didnt, doesnt, isnt, wasnt, wont, without), pronouns (i, me, my, myself) and signal words (someone, anyone, somebody, again, already, still, yet). An `assert` in the file stops a protected word from ever entering the list. The full-list variant of DEC-011 is dropped and its result files removed from the repository; its numbers stay in DEC-011 as history.
- **Why:** "There is a payment I did not make" must keep "not"; the bank's own fraud rules rely on "don't recognise" and "didn't make"; "someone used my card" and "still not arrived" carry the meaning of the message.
- **Result with the protected list** (`results/val/baseline_stop_safe.json`, `results/field/a_baseline_stop_safe.json`): validation fraud missed 0 of 119, out of scope 3 of 100, misroutes 2.1%, auto-routed 81.3%, Rs 2,919 (Rs 190 more than no removal); field sample A fraud missed **4 of 90** (against 0 with no removal), Rs 31,478.
- **E, Explain and record:** even with every negation protected, removing stopwords leaks fraud on other people's wording, so DEC-011 stands: the shipped models remove no words.
- **Note:** the plan's entry for claim 2 (the vendor's 93%) becomes DEC-013.

### DEC-013 Stopword versions of every model, kept alongside the shipped ones

- **Date and owner:** Wed 9 Dec 2026, Adi. **Reviewed by:** <name>, in pull request <#n>.
- **P, Partition:** `data/splits/` unchanged since commit a871318 (Stage 1); `python src/data.py` rebuilds it byte for byte and `accept.py leaks` passes. Stopwords are removed in memory only, with the protected list of DEC-012.
- **O, One change:** each model retrained with stopwords removed, everything else equal (`run_stopwords.sh`). The neural versions (`src/neural_stopwords.py`) get their own operating point from their own sweep: 0.80 with fraud rule 0.05 is the cheapest point where every term passes (`results/val/neural_stop_sweep.csv`). Their validation loss is lowest at epoch 8 (0.723, against 0.629 without stopword removal; `results/neural_stop_loss.csv`).
- **Results:**

| Model | Stopwords | Val fraud missed (of 119) | Val out of scope (of 100) | Val misroutes | Val auto-routed | Val cost per 1,000 | Field A fraud missed (of 90) | Field A cost per 1,000 |
|---|---|---|---|---|---|---|---|---|
| Baseline | kept | 0 | 4 | 1.3% | 80.8% | Rs 2,729 | 0 | Rs 8,711 |
| Baseline | removed | 0 | 3 | 2.1% | 81.3% | Rs 2,919 | 4 | Rs 31,478 |
| Neural (nn.EmbeddingBag) | kept | 0 | 8 | 1.3% | 74.7% | Rs 3,416 | 4 | Rs 30,867 |
| Neural (nn.EmbeddingBag) | removed | 1 | 10 | 2.3% | 76.9% | Rs 4,725 | 3 | Rs 25,344 |
| Neural (own embedding) | removed | 1 | 10 | 2.3% | 76.9% | Rs 4,725 | 3 | Rs 25,344 |

Files: `results/val/{baseline,baseline_stop_safe,neural,neural_stop,neural_own_stop}.json` and the matching `results/field/a_*.json`.
- **E, Explain and record:** removing stopwords makes the baseline worse on field A (0 to 4 fraud missed) and makes the neural model worse on validation (Rs 1,309 more, fraud and out-of-scope both at their limits), though slightly better on field A (4 to 3 fraud missed). No stopword version beats the shipped baseline on any term that matters, so the shipped models stay without stopword removal; the stopword versions stay in the repository as the compared alternative.
- **Note:** the plan's entry for claim 2 (the vendor's 93%) becomes DEC-014.
