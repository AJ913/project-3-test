"""Regenerate the threshold trade-off chart from saved validation results.

    python src/chart.py baseline    # reads results/val/baseline_sweep.csv, writes results/baseline_tradeoff.png
"""
import csv
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from settings import OPERATING_POINT, RESULTS


def main(system="baseline"):
    rows = list(csv.DictReader(open(RESULTS / "val" / f"{system}_sweep.csv", encoding="utf-8")))
    ops = json.loads(OPERATING_POINT.read_text(encoding="utf-8"))
    chosen = ops["points"][f"{system}_v1"]
    series = {"fraud rule (fraud prob >= %.2f -> HUMAN)" % chosen["fraud_threshold"]: chosen["fraud_threshold"],
              "no fraud rule": 1.01}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    panels = [("auto_share", "Messages auto-routed (share)", 0.70, "at least 70%"),
              ("misroute_rate", "Misroutes among auto-routed", 0.03, "at most 3%"),
              ("fraud_missed", "Fraud messages in a wrong queue (of 119)", 1, "at most 1 of 119"),
              ("cost_per_1000", "Cost per 1,000 messages (Rs)", 12000, "below Rs 12,000")]
    for ax, (key, title, limit, label) in zip(axes.flat, panels):
        for (name, f), style in zip(series.items(), ["-o", "--s"]):
            pts = [r for r in rows if abs(float(r["fraud_threshold"]) - f) < 1e-9]
            ax.plot([float(r["threshold"]) for r in pts], [float(r[key]) for r in pts], style, ms=4, label=name)
        ax.axhline(limit, color="grey", lw=1, ls=":", label=f"client limit, {label}")
        ax.axvline(chosen["threshold"], color="black", lw=1, alpha=0.5)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("Confidence threshold (top queue probability)")
    axes[0][0].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"{system}: operating point trade-off on validation (vertical line = chosen threshold "
                 f"{chosen['threshold']:.2f}, fraud threshold {chosen['fraud_threshold']:.2f})", fontsize=11)
    fig.tight_layout()
    out = RESULTS / f"{system}_tradeoff.png"
    fig.savefig(out, dpi=120)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "baseline")
