"""System 1: Bank's exact keyword router built from unmodified client/keyword_rules.csv.

Applies the 7 ordered regular-expression rules from client/keyword_rules.csv
in ascending `order`. First matching rule wins; no match or empty/invalid input
defers to HUMAN. Output CSV matches client/accept.py (`id,queue,confidence`).
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLIENT_DIR = ROOT / "client"
RULES_PATH = CLIENT_DIR / "keyword_rules.csv"


class KeywordRouter:
    """Exact bank keyword router loading unmodified client/keyword_rules.csv."""

    def __init__(self, rules_path: Path = RULES_PATH) -> None:
        rows = []
        with rules_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rows.append((int(row["order"]), row["queue"].strip(), row["pattern"].strip()))
        rows.sort(key=lambda r: r[0])
        self.rules: List[Tuple[int, str, str, re.Pattern[str]]] = [
            (order, queue, pattern, re.compile(pattern, flags=re.IGNORECASE))
            for order, queue, pattern in rows
        ]

    def predict_one(self, text: str) -> Dict[str, object]:
        raw = "" if text is None else str(text)
        alpha_count = sum(1 for ch in raw if ch.isalpha())
        if not raw.strip() or alpha_count < 2:
            return {
                "queue": "HUMAN",
                "confidence": 0.0,
                "auto_routed": False,
                "reason_code": "empty_or_invalid_input",
                "matched_rule": None,
            }

        for order, queue, pattern, regex in self.rules:
            if regex.search(raw):
                return {
                    "queue": queue,
                    "confidence": 1.0,
                    "auto_routed": True,
                    "reason_code": f"keyword_rule_order_{order}",
                    "matched_rule": pattern,
                }

        return {
            "queue": "HUMAN",
            "confidence": 0.0,
            "auto_routed": False,
            "reason_code": "no_keyword_match",
            "matched_rule": None,
        }

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for idx, row in df.iterrows():
            res = self.predict_one(str(row["text"]))
            rows.append(
                {
                    "id": row["id"] if "id" in df.columns else f"row_{idx:05d}",
                    "queue": res["queue"],
                    "confidence": res["confidence"],
                }
            )
        return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the bank's keyword router from client/keyword_rules.csv")
    parser.add_argument("--input-csv", default=str(ROOT / "data" / "splits" / "val.csv"))
    parser.add_argument("--output-csv", default=str(ROOT / "results" / "val" / "keyword.csv"))
    parser.add_argument("--score-out", default=str(ROOT / "results" / "val" / "keyword.json"))
    parser.add_argument("--no-score", action="store_true")
    args = parser.parse_args()

    router = KeywordRouter()
    in_path = Path(args.input_csv)
    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(in_path)
    preds = router.predict_dataframe(df)
    preds.to_csv(out_path, index=False, lineterminator="\n")
    print(f"[OK] Wrote {len(preds)} keyword predictions to {out_path}")

    if not args.no_score:
        cmd = [
            sys.executable,
            str(CLIENT_DIR / "accept.py"),
            "score",
            "--gold",
            str(in_path),
            "--pred",
            str(out_path),
        ]
        if args.score_out:
            cmd.extend(["--out", str(args.score_out)])
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
