"""Draw every benchmark figure from the saved result files (no training).

    python scripts/make_figures.py

Reads results/benchmark/ and writes PNGs to results/benchmark/figures/.
Blue = classical models, orange = neural models, in every chart.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "results" / "benchmark"
FIG = B / "figures"
COLOR = {"classical": "#257de0", "neural": "#f47230"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "figure.dpi": 150,
                     "savefig.bbox": "tight"})


def legend(ax):
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COLOR["classical"], label="Classical (TF-IDF + LR)"),
                       Patch(color=COLOR["neural"], label="Neural")], frameon=False, loc="lower right")


def hbar(df, col, title, xlabel, fname, err=None, fmt="{:.3f}", log=False, xlim=None):
    d = df.sort_values(col)
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(d) + 1.2))
    y = np.arange(len(d))
    ax.barh(y, d[col], color=[COLOR[f] for f in d.family], height=0.6,
            xerr=d[err] if err else None, error_kw={"ecolor": INK, "capsize": 3, "lw": 1})
    ends = d[col] + (d[err] if err else 0)
    for yi, v, e in zip(y, d[col], ends):
        ax.text(e, yi, "  " + fmt.format(v), va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, d.model_name)
    ax.grid(axis="y", visible=False)
    if log:
        ax.set_xscale("log")
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    legend(ax)
    fig.savefig(FIG / fname)
    plt.close(fig)


def confusion_figs(name, labels):
    cm = pd.read_csv(B / "confusion_matrices" / f"{name}.csv", index_col=0).values
    for normed in (False, True):
        m = cm / cm.sum(1, keepdims=True) if normed else cm
        fig, ax = plt.subplots(figsize=(22, 21))
        im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1 if normed else m.max())
        ax.set_xticks(range(77), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(77), labels, fontsize=7)
        ax.grid(False)
        ax.set_xlabel("Predicted intent")
        ax.set_ylabel("True intent")
        kind = "row-normalised (share of each true intent)" if normed else "counts (40 test messages per intent)"
        ax.set_title(f"{name}: 77-class confusion matrix on the Banking77 test set, {kind}", loc="left", fontsize=14)
        fig.colorbar(im, ax=ax, fraction=0.025)
        fig.savefig(FIG / f"confusion_{name}{'_normalized' if normed else ''}.png", dpi=110)
        plt.close(fig)


def per_class(names, labels, df):
    rep = {n: json.loads((B / "reports" / f"{n}_classification_report.json").read_text()) for n in names}
    f1 = pd.DataFrame({n: [rep[n][l]["f1-score"] for l in labels] for n in names}, index=labels)
    f1 = f1.sort_values(names[0])
    fig, ax = plt.subplots(figsize=(9, 18))
    y = np.arange(77)
    fam = df.set_index("model_name").family
    for n, mk in zip(names, ("o", "D")):
        ax.scatter(f1[n], y, s=26, marker=mk, color=COLOR[fam[n]], label=n, zorder=3)
    if len(names) == 2:
        ax.hlines(y, f1.min(axis=1), f1.max(axis=1), color=MUTED, lw=1, zorder=2)
    ax.set_yticks(y, f1.index, fontsize=7.5)
    ax.set_xlim(0.6, 1.01)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("F1 on the Banking77 test set (40 messages per intent)")
    ax.set_title("Per-intent F1, sorted by " + names[0], loc="left", fontsize=12)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(FIG / "per_class_f1.png")
    plt.close(fig)
    f1.to_csv(B / "metrics" / "per_class_f1_top_models.csv")


def curves():
    files = sorted((B / "training_curves").glob("*_seed42.csv"))
    if not files:
        return
    cols = 4
    rows = -(-len(files) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
    for ax, f in zip(axes.flat, files):
        h = pd.read_csv(f)
        ax.plot(h.epoch, h.train_loss, color=COLOR["classical"], lw=2, label="train loss")
        ax.plot(h.epoch, h.val_loss, color=COLOR["neural"], lw=2, label="validation loss")
        best = h.val_loss.idxmin()
        ax.scatter(h.epoch[best], h.val_loss[best], s=40, color=INK, zorder=3)
        ax.set_title(f.stem.replace("_seed42", ""), loc="left", fontsize=10)
        ax.set_xlabel("epoch")
    for ax in list(axes.flat)[len(files):]:
        ax.axis("off")
    axes.flat[0].legend(frameon=False)
    fig.suptitle("Neural training curves (seed 42); dot = kept epoch (lowest validation loss)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(B / "model_comparison.csv")
    labels = json.loads((ROOT / "artifacts" / "checkpoints" / df.model_name.iloc[0] / "labels.json").read_text())
    lo = max(0.0, df.macro_f1.min() - 0.03)
    hbar(df, "macro_f1", "Macro F1 on the Banking77 test set (3,080 messages, 77 intents)",
         "Macro F1 (neural: mean of 3 seeds, bar = 1 standard deviation)", "macro_f1_comparison.png",
         err="macro_f1_std", xlim=(lo, 0.93))
    hbar(df, "accuracy", "Accuracy on the Banking77 test set", "Accuracy", "accuracy_comparison.png",
         err="accuracy_std", xlim=(lo, 0.93))
    hbar(df, "training_time_seconds", "Training time (CPU, 4 threads)", "Seconds, log scale",
         "training_time_comparison.png", fmt="{:.1f}s", log=True)
    hbar(df, "inference_latency_ms", "Inference latency, one message at a time (median of 1,000)",
         "Milliseconds, log scale", "inference_latency_comparison.png", fmt="{:.3f} ms", log=True)
    hbar(df, "model_size_mb", "Model size on disk", "MB, log scale", "model_size_comparison.png",
         fmt="{:.2f} MB", log=True)
    hbar(df, "generalization_gap", "Generalisation gap: train macro F1 minus test macro F1",
         "Gap (lower = less memorisation)", "generalization_comparison.png")
    best_c = df[df.family == "classical"].sort_values("val_macro_f1").model_name.iloc[-1]
    best_n = df[df.family == "neural"].sort_values("val_macro_f1").model_name.iloc[-1]
    winner = df.sort_values("val_macro_f1").model_name.iloc[-1]
    rival = df[df.model_name != winner].sort_values("macro_f1").model_name.iloc[-1]   # closest on test
    per_class([winner, rival], labels, df)
    for n in {winner, rival, best_c, best_n}:
        confusion_figs(n, labels)
    curves()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
