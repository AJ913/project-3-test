# Original source snapshots

This folder keeps the two other team repositories exactly as they were received, so no
original implementation is lost when the work is consolidated. Nothing here is imported
by the benchmark code; the benchmark re-implements each model in `src/banking77/` and
cites the original file it came from.

Repository A is not copied here: it is this repository. Its original files stay in place
at the root (`src/`, `client/`, `docs/`, `models/`, `results/`, ...) with their full Git
history (45 commits up to `09be1e5`).

| Folder | Received as | SHA-256 of the archive | Git history in the archive |
|---|---|---|---|
| `original_repo_b/` | `Build3_Support_Inbox_Triage (1)ks.zip` | `afff339d19b0713813961c104a4584a2d49980e6c3bfd639280ac16011767ae5` | 2 commits on `master` (`5c516ea`, `7603fce`), no remote |
| `original_repo_c/` | `support-inbox-triage12.zip` | `245d0e968372e4e34e004f61576136e28aa663690635863e67739f2c69db9ecc` | 5 commits on `main` (`a2d1935` .. `ffcd40e`), no remote |
| (this repository) | `Buid_week_3-main.zip` | `00bdfe84dc12ad95789e6d38bf2ea65aa3ac49a5ed65dcd09437be1800128b6d` | Zip had no `.git`; its files are identical to commit `09be1e5` |

## What was left out of the snapshots, and why

- `.git/` folders: version history is described above, not copied.
- `data/raw/`: the public Banking77 and CLINC150 downloads; `client/build_data.py` fetches them again.
- `__pycache__/`, `.pytest_cache/`: generated files.
- Binary checkpoints and probability arrays (large, and pickles can run code when loaded). They are
  listed here with their hashes so they can be matched if the originals are needed:

| Original path | Bytes | SHA-256 |
|---|---|---|
| B `results/emb_keepstop.pkl` | 2,374,822 | `2b97e3f92d797c162b6842e68be989c25bcecc7640c046e7bf0db65844c44f56` |
| B `results/emb_dropstop.pkl` | 2,045,750 | `a385b3aeaf69b0349cbc72aa170417d50727ca639bc1cafebd501caf160eec5e` |
| C `models/baseline.joblib` | 12,804,542 | `0f1a712c7458454213347ad132c22bd4f6d5486c13f20405c5fed2686bbc41ae` |
| C `models/baseline_before.joblib` | 5,794,117 | `877c656cc0ed14756fdf10648af8433c4a4647a759130aaabe6462cc39bdfa58` |
| C `models/neural.pt` | 6,691,764 | `0cfa163c074fed799084ecd6533fd1e246bca18aca536e1fe57c2c61760387f8` |
| C `models/neural_bilstm.pt` | 2,104,731 | `24f01f4e9cf352a7bf57458740bc9c870a6cb54588d6ccd3078f5ff185e6e82a` |
| C `results/val/val_probs_baseline.npz` | 1,403,435 | `2a70a2c3caefbcd81fb1546844a2f7ff42142bb8952bfcd6554243361a4d0320` |
| C `results/val/val_probs_baseline_before.npz` | 1,398,698 | `9c7574b4a002cfa3c35d389fc6b7b73bcb701c98525bc8873682151e20a60e08` |
| C `results/val/val_probs_neural.npz` | 1,400,598 | `e2cc7c9279983db09f2d2c0bafdafa80186a9aadc55aaf8cd2bfa7a853b71317` |

## Known gap

Repository B's README cites a notebook, `Build_Week_3_newitr1.ipynb` (DistilBERT, MiniLM + logistic
regression, MLP). It was not in any of the three archives, so those models are not part of this
project until the notebook is supplied.

## Authorship

Git author names recorded in the archives: Repository B `student`, Repository C `OmRohamare`.
A Git author name is what the committer typed, not a verified identity. Team names and handles
belong in `docs/CONTRIBUTIONS.md` once the team confirms them.
