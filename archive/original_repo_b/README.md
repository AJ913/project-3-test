# Build 3 — Support Inbox Triage (official client kit, Banking77 -> 7 queues + HUMAN)

Run from repo root (client files in client/, raw downloads in data/raw/ named as build_data.py expects):
    python3 client/build_data.py          # hashes match the client's copy
    python3 src/run_final.py              # splits, 4 systems, thresholds on validation only, prediction CSVs
    python3 client/accept.py leaks --train data/splits/train.csv --val data/splits/val.csv
    python3 client/accept.py score --gold data/splits/val.csv --pred results/val/<system>.csv
    python3 client/accept.py test --pred results/final/<system>.csv --name <system>   # frozen test, logged
    python3 src/predict.py "my card isn't working"                                      # empty/nonsense -> HUMAN
    python3 src/ablation_negonly.py       # keep all / drop all / drop all but negations

## Data decisions (recorded)
- Train/val: Banking77 train only (10,003) -> de-duplicated on the scorer's normalisation, 57 rows removed (duplicates and any text present in frozen test or field A), stratified 85/15 -> 8,454 train / 1,492 val + 100 CLINC oos_val = 1,592 validation rows. Leak check passes.
- oos_train.csv is not used. OOS handled by the confidence threshold only.
- Threshold chosen per system on validation (lowest cost among settings meeting my copy of the terms); the frozen test was scored once per final system (see results/test_runs.log).

## Frozen test (3,380 msgs, client scorer, commit 5c516ea)
| system | fraud missed (<=4/240) | OOS auto (<=30/300) | misroutes of auto (<=3%) | auto-routed (>=70%) | cost/1000 (<Rs 12,000) | all terms |
|---|---|---|---|---|---|---|
| bank keyword rules | 84 | 9 | 22.6% | 71.5% | 59,593 | FAIL |
| TF-IDF + LR | 4 | 15 | 1.3% | 79.1% | 5,283 | PASS |
| custom embedding, stopwords KEPT (3-seed avg) | 0 | 26 | 1.3% | 78.8% | 2,960 | PASS |
Stopwords REMOVED variant: scored on validation only (Rs 4,902 vs 3,992 for keep, auto 74.4% vs 81.0%, 1 fraud missed in both); not scored on frozen test.

## Custom embedding capability (stopwords kept)
- Model: nn.EmbeddingBag(mean) + dropout + linear 77, built from scratch, own tokenizer keeping not/no/never/isn't (contractions also emit "not"). Early stopping on validation loss, loss per epoch in results/loss_log.csv, curves in results/loss_curves.png.
- Ablation (3 seeds, unigram, in-domain frozen test accuracy; looked at once for this analysis, not used to select anything): keep all 0.898 ± 0.003; drop all but negations 0.856; drop all 0.854. Negation messages (n=704): 0.874 vs 0.841 vs 0.836.
- Reading: removing stopwords costs ~4 points; keeping only the negations recovers almost none of it, so other function words (my, how, can, is) carry intent too.
- Limit: a mean of word vectors cannot compose "isn't stolen" vs "is stolen"; the model learns negation only as a statistical cue. 10-sentence hand probe (earlier run): keep 10/10, drop 9-10/10 — too small to claim anything.

## Field sample A (distribution shift, CLINC phrasing) — honest weak spot
All systems fail the terms on field A: TF-IDF auto-routes 36%, 1 fraud missed, 6.9% misroutes (Rs 14,222/1000); stopword-kept embedding auto-routes 44%, 6/90 fraud missed, Rs 41,589; stopword-removed embedding 30% auto, 1/90 fraud, 2.8% misroutes, Rs 14,289; keyword rules Rs 151,078. Here stopword-keeping did NOT help and missed more fraud; the CLINC messages are phrased differently from Banking77, so a 77-intent model trained on 8k Banking77 messages transfers poorly. Needs field B, more data, and per-model threshold re-checks before any claim of robustness.

## Errors found in Build_Week_3_newitr1.ipynb (fixed here)
1. `model` reused for SentenceTransformer, LogisticRegression and MLP -> distinct names (`model_1` stays DistilBERT).
2. Test set used to compare models, pick alpha and inspect errors -> thresholds/early stopping on validation only.
3. Different splits per model -> one saved, de-duplicated, leak-checked split.
4. MLP: no validation set, no early stopping, no seeds -> added, with per-epoch loss log.
5. DistilBERT 3 epochs underfits (val acc 0.83); final classification_report cell prints nothing.
6. 77-way accuracy only: no queue map, OOS handling, HUMAN threshold, cost model or predict command.
7. Mentor prompt says MLP ~91.43%; notebook output says 0.9162.

## Not done
Field sample B (needs the team's own labelled data), MiniLM+MLP, DistilBERT/LSTM re-runs under the new split, error sheet of 30 validation misroutes, calibration curve, change requests, decision log, videos. The per-system numbers are single runs of the pipeline above.
