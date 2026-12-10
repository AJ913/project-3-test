"""Predict the Banking77 intent of one or more messages with a saved benchmark model.

    python scripts/predict.py "I want to transfer money to another bank account"
    python scripts/predict.py --model artifacts/checkpoints/bilstm_c --top-k 5 "my card was stolen"

Without --model it uses artifacts/best_model.json (written when the winner is chosen).
Confidence scores are uncalibrated model probabilities.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from banking77 import Banking77Classifier  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("texts", nargs="+")
    ap.add_argument("--model", help="checkpoint folder; default: the selected best model")
    ap.add_argument("--top-k", type=int, default=3)
    a = ap.parse_args()
    path = a.model or ROOT / json.loads((ROOT / "artifacts" / "best_model.json").read_text())["checkpoint"]
    clf = Banking77Classifier.load(path)
    for r, t in zip(clf.predict_batch(a.texts, a.top_k), a.texts):
        print(json.dumps({"text": t, **r}, indent=2))


if __name__ == "__main__":
    main()
