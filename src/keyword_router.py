"""The bank's current keyword router, built from client/keyword_rules.csv.

Ordered rules, first match wins, no match means HUMAN. Matching is
case-insensitive on the raw text, because the client's patterns include
apostrophes (don'?t) and word boundaries.

    python src/keyword_router.py data/splits/val.csv results/val/keyword.csv
    python src/keyword_router.py --text "I lost my card yesterday"
"""
import argparse
import csv
import re
from pathlib import Path

from settings import CLIENT


def load_rules(path=CLIENT / "keyword_rules.csv"):
    with open(path, newline="", encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["order"]))
    return [(r["queue"], re.compile(r["pattern"], re.IGNORECASE)) for r in rows]


def route(text, rules):
    for queue, pattern in rules:
        if pattern.search(text or ""):
            return queue
    return "HUMAN"


def predict_file(src, dst, rules):
    with open(src, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "queue"])
        for r in rows:
            w.writerow([r["id"], route(r["text"], rules)])
    print(f"Wrote {len(rows)} predictions to {dst}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("src", nargs="?")
    p.add_argument("dst", nargs="?")
    p.add_argument("--text")
    a = p.parse_args()
    rules = load_rules()
    if a.text is not None:
        print(route(a.text, rules))
    else:
        predict_file(a.src, a.dst, rules)


if __name__ == "__main__":
    main()
