# AI Usage Log (`ai/build_session_log.md`)

Transparent record of AI-assisted engineering for Build 3 per Brief Page 17, stating what was kept and what was rejected.

## Session Summary

- **Tool:** Antigravity Coding Assistant.
- **What was kept (independently verified with unmodified `client/build_data.py`, `client/accept.py`, `tools/pm_review.py`, and `pytest`):**
  1. Clean repository initialization directly from the unmodified official `C2_W10_Build3_Kit/repo-starter/` (preserving byte-for-byte untouched `client/`, `.github/`, `tools/`, `prompts/`, `setup.sh`, `docs/ERROR_TAGS.md`, `docs/SCRUM_PLAN.md`).
  2. Duplicate-grouped 77-intent stratified splitting in `src/data.py` matching `client/accept.py norm()`, verified with `client/accept.py leaks` (`0` validation rows in train, `0` `field_a.csv` rows in train).
  3. Exact bank keyword router (`src/keyword_router.py`) reading the 7 ordered regex patterns in unmodified `client/keyword_rules.csv` (`results/val/keyword.json`: 23.1% misroutes, 63/162 fraud misses, Rs 69,910/1k).
  4. 4-Stage Bayes-Risk Decision Cascade (`src/calibration.py`) combining scalar temperature scaling, 77-intent Shannon entropy $H_{\text{norm}}(p_{77})$, explicit `OUT_OF_SCOPE` probability, asymmetric `0.006` fraud safety veto, and expected cost check $E[\text{Cost}(q^*)] < \text{Rs } 12$.
  5. Classical baseline (`src/baseline.py` + `src/text_utils.py`), 4 PROVE ablations (`Alts A–D`), Stage 4 controlled change (`char_wb (3,5)` + train-only Ying & Thomas OOF noise down-weighting), PyTorch `TriageEmbeddingBag` + linear ablation + packed `TriageBiLSTM` (`src/neural.py`), zero-retraining CLI (`src/predict.py`), and 15 smoke/guardrail tests (`tests/test_triage.py`).
- **What was rejected & corrected after audit:**
  1. **Rejected** an earlier standalone reconstruction of `client/` files and rebuilt the repository from scratch using the exact unmodified kit `client/` files (`frozen_test.csv` SHA-256 `6f0c377f...`, `field_a.csv` SHA-256 `cda57b14...`).
  2. **Rejected** synthetic/AI-generated Field Sample B messages (`data/field_b.csv`); removed all synthetic rows and replaced them with an empty human-collection template (`data/field_b_template.csv`) + ready-to-run `python -m src.evaluate --field-b` pipeline for real messages written by people outside the team.
  3. **Rejected** running `client/accept.py test` early or on a dirty working tree; sealed `data/frozen_test.csv` until Thursday 10 Dec (`v1-freeze`) with an explicit `--confirm-freeze` + clean-git-tree guard in `src/evaluate.py`.
  4. **Rejected** single symmetric confidence thresholding (`Alt D`) and choosing `TriageBiLSTM` over `TriageEmbeddingBag` as R3 core neural artifact, documenting all trade-offs with validation numbers in `docs/DECISIONS.md`.
