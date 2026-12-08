"""Export validation misroutes for docs/ERROR_SHEET.csv.

    python src/errors.py baseline > docs/ERROR_SHEET.csv

Rule (written before reading): all auto-routed misroutes of the system on
validation, sorted by confidence, highest first. Cause tags are filled by hand.
"""
import csv
import sys

from settings import RESULTS, SPLITS


def main(system="baseline"):
    gold = {r["id"]: r for r in csv.DictReader(open(SPLITS / "val.csv", encoding="utf-8"))}
    pred = list(csv.DictReader(open(RESULTS / "val" / f"{system}.csv", encoding="utf-8")))
    mis = [p for p in pred if p["queue"] != "HUMAN" and p["queue"] != gold[p["id"]]["queue"]]
    mis.sort(key=lambda p: -float(p["confidence"]))
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["id", "text", "gold_queue", "predicted_queue", "confidence", "cause_tag", "note", "reviewer"])
    for p in mis[:30]:
        g = gold[p["id"]]
        w.writerow([p["id"], g["text"], g["queue"], p["queue"], p["confidence"], "", f"gold intent {g['intent']}", ""])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "baseline")
