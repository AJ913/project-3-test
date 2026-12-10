"""Paired bootstrap on the test set: is the top model's macro F1 lead over each rival real?

    python scripts/significance.py

Resamples the 3,080 test messages with replacement (2,000 times, seed 0), recomputes
macro F1 for both models on the same resample, and reports the 95% interval of the
difference. Neural rivals use their seed-42 predictions (the saved checkpoint).
Writes results/benchmark/significance.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "results" / "benchmark"


def main(n_boot=2000):
    comp = pd.read_csv(B / "model_comparison.csv")
    top = comp.sort_values("val_macro_f1").model_name.iloc[-1]
    preds = {m: pd.read_csv(B / "predictions" / f"{m}_test.csv") for m in comp.model_name}
    labels = sorted(preds[top].true_intent.unique())
    idx = {l: i for i, l in enumerate(labels)}
    y = preds[top].true_intent.map(idx).to_numpy()
    rng = np.random.default_rng(0)
    samples = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    out = {"reference": top, "n_boot": n_boot, "comparisons": []}
    pa = preds[top].predicted_intent.map(idx).to_numpy()
    for m in comp.model_name:
        if m == top:
            continue
        pb = preds[m].predicted_intent.map(idx).to_numpy()
        diffs = np.array([f1_score(y[s], pa[s], average="macro", labels=range(77), zero_division=0)
                          - f1_score(y[s], pb[s], average="macro", labels=range(77), zero_division=0) for s in samples])
        point = f1_score(y, pa, average="macro") - f1_score(y, pb, average="macro")
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        out["comparisons"].append({"rival": m, "macro_f1_difference": float(point), "ci95_low": float(lo),
                                   "ci95_high": float(hi), "share_of_resamples_reference_better": float((diffs > 0).mean()),
                                   "significant_at_95": bool(lo > 0 or hi < 0)})
        print(f"{top} - {m}: {point:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
    (B / "significance.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
