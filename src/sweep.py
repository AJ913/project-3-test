"""Sweep the operating point on validation probabilities, never on the frozen test.

    python src/sweep.py baseline     # reads results/val/baseline_probs.csv, writes results/val/baseline_sweep.csv

For each threshold t (and each fraud threshold f) it applies src/baseline.decide
and counts the client's terms the same way client/accept.py does. The numbers we
report for a chosen point always come from accept.py itself, not from this file.
"""
import csv
import sys

from baseline import OOS, QUEUES, decide
from settings import RESULTS, SPLITS

COST_MIS, COST_HUMAN, COST_FRAUD = 40, 12, 2000
THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(13)] + [0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]   # 0.30 to 0.99
FRAUD_THRESHOLDS = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 1.01]   # 1.01 = no fraud rule


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def terms(gold, preds):
    n = len(gold)
    auto = [i for i in gold if preds[i] != "HUMAN"]
    mis = sum(preds[i] != gold[i] for i in auto)
    fraud_missed = sum(gold[i] == "FRAUD" and preds[i] not in ("HUMAN", "FRAUD") for i in gold)
    oos_auto = sum(gold[i] == OOS and preds[i] != "HUMAN" for i in gold)
    humans = n - len(auto)
    cost = (mis * COST_MIS + humans * COST_HUMAN + fraud_missed * COST_FRAUD) / n * 1000
    return {"auto_share": len(auto) / n, "misroute_rate": mis / len(auto) if auto else 0.0, "misroutes": mis,
            "fraud_missed": fraud_missed, "oos_auto": oos_auto, "humans": humans, "cost_per_1000": cost}


def sweep(system):
    gold = {r["id"]: r["queue"] for r in read(SPLITS / "val.csv")}
    probs = read(RESULTS / "val" / f"{system}_probs.csv")
    rows = []
    for f in FRAUD_THRESHOLDS:
        for t in THRESHOLDS:
            op = {"threshold": t, "fraud_threshold": f, "fraud_route_threshold": t}
            preds = {}
            for r in probs:
                p = {q: float(r[q]) for q in QUEUES + [OOS]}
                preds[r["id"]] = decide(p, op, int(r["known_words"]) > 0)[0]
            rows.append({"threshold": t, "fraud_threshold": f, **terms(gold, preds)})
    out = RESULTS / "val" / f"{system}_sweep.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"Wrote {len(rows)} operating points to {out}")
    return rows


if __name__ == "__main__":
    sweep(sys.argv[1] if len(sys.argv) > 1 else "baseline")
