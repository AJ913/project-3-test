# Who did what

Marks are individual. Each member's marks rest on that member's own commits, reviews, answers and chapter in the main video. This file is the map that points to that evidence; the evidence itself is the git history.

## Rules every member follows

1. Commit under your own GitHub account, with the name and email of that account.
2. Every change lands through a pull request reviewed by a named teammate. Nobody merges their own pull request.
3. Work done in a pair carries a `Co-authored-by:` line in the commit message for the second person.
4. Every member has a chapter in the main video and explains their own part in it.
5. Any member may be asked about any part of the project, so read every pull request your team merges.

## Roles

| Role | Owns in code | Owns as a decision |
|---|---|---|
| Data and Evaluation Owner | `src/data.py`, the split, the leak check, the final frozen-test runs | What counts as a fair test |
| Baseline and Operating-Point Owner | `src/baseline.py`, the trade-off chart | The threshold and any fraud rule |
| Neural Model Owner | `src/neural.py`, `src/neural_own.py`, `run_neural_own.sh`, the loss log and curve | The stopping rule and the model choice |
| Product and Field Owner | `src/predict.py`, field sample B scoring, the cost chart, `docs/PRD.md` | Whether to ship, in the client's money |

## Members

### Adi (AJ913)

| Field | Entry |
|---|---|
| Role | Data and Evaluation Owner; Baseline and Operating-Point Owner; Neural Model Owner; Product and Field Owner |
| Files I own | `src/settings.py`, `src/text.py`, `src/data.py`, `src/audit.py`, `src/keyword_router.py`, `src/baseline.py`, `src/sweep.py`, `src/chart.py`, `src/ablate.py`, `src/errors.py`, `config/operating_point.json`, `src/neural.py`, `src/neural_own.py`, `run_neural_own.sh`, `src/loss_chart.py`, `run_neural.sh`, `score_field_b.sh`, `docs/PRD.md`, `docs/DATA_AUDIT.md`, `docs/DECISIONS.md`, `data/splits/` |
| Pull requests I authored | <#n> |
| Pull requests I reviewed | |
| Decisions I own | DEC-001 to DEC-009 |
| The one number I will defend, and its file | Keyword router leaves 43 of 119 validation fraud messages in a wrong queue, `results/val/keyword.json` |
| My chapter in the main video (start time) | |

## Banking77 77-class benchmark (consolidation, Dec 2026)

The benchmark re-implements models from three team repositories. Credit for each original implementation follows the source it came from (see `README.md` section 9 and `archive/README.md`). Names below are placeholders until each member confirms them; nothing here claims who wrote what beyond what Git records.

| Role | Member | GitHub | Original work this role draws on |
|---|---|---|---|
| NLP data and evaluation engineer | Member 1 (to confirm) | `@handle-1` | Repo A split and data audit (Git: AJ913) |
| Classical ML engineer | Member 2 (to confirm) | `@handle-2` | TF-IDF models in Repos A, B, C |
| Deep learning engineer | Member 3 (to confirm) | `@handle-3` | Neural models in Repos A, B, C |
| MLOps and integration engineer | Member 4 (to confirm) | `@handle-4` | Prediction CLIs and tests in Repos A and C |

Recorded Git authors: Repository A, AJ913 (45 commits); Repository B, "student"; Repository C, "OmRohamare". The notebook `Build_Week_3_newitr1.ipynb` (DistilBERT, MiniLM, MLP) is cited in Repository B but was not available; its author is not recorded.
