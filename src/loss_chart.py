"""Redraw the neural model's loss curves from results/neural_loss.csv.

    python src/loss_chart.py      # writes results/neural_loss.png
"""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from settings import NEURAL, RESULTS


def main():
    rows = list(csv.DictReader(open(RESULTS / "neural_loss.csv", encoding="utf-8")))
    ep = [int(r["epoch"]) for r in rows]
    best = next(int(r["epoch"]) for r in rows if r["best"] == "1")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(ep, [float(r["train_loss"]) for r in rows], "-o", ms=4, label="training loss")
    ax.plot(ep, [float(r["val_loss"]) for r in rows], "--s", ms=4, label="validation loss")
    ax.axvline(best, color="black", lw=1, alpha=0.6, label=f"kept: epoch {best} (lowest validation loss)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title(f"Neural model (mean of embeddings): stopped after {ep[-1]} epochs, patience {NEURAL['patience']}")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = RESULTS / "neural_loss.png"
    fig.savefig(out, dpi=120)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
