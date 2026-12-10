"""Role 3/4: Error Analysis, Ying & Thomas OOF Noise Audit & 50-Row Label Quality Sampler.

Aligned with official docs/ERROR_SHEET.csv columns:
  id,text,gold_queue,predicted_queue,confidence,cause_tag,note,reviewer
and official docs/ERROR_TAGS.md taxonomy:
  label_noise, two_queues, map_disagreement, unseen_word, negation,
  two_requests, too_short, oos_as_banking, fraud_signal_missed, other
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.baseline import build_vectorizer
from src.calibration import OOS_LABEL, load_intent_to_queue

ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "data" / "splits"
RESULTS_VAL_DIR = ROOT / "results" / "val"
DOCS_DIR = ROOT / "docs"


def run_train_oof_audit(seed: int = 42) -> Dict[str, Any]:
    """5-fold Out-of-Fold Confident Learning & Cross-Queue Confusion Audit strictly on Train."""
    train_df = pd.read_csv(SPLITS_DIR / "train.csv")
    i2q = load_intent_to_queue()

    texts = train_df["text"].astype(str).tolist()
    y_intent = train_df["intent"].astype(str).to_numpy()
    y_queue = train_df["queue"].astype(str).to_numpy()

    classes = sorted(train_df["intent"].astype(str).unique().tolist())
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    y_int = np.array([cls_to_idx[c] for c in y_intent], dtype=np.int64)

    vec = build_vectorizer(use_char_ngrams=True)
    X = vec.fit_transform(texts)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_probs = np.zeros((len(train_df), len(classes)), dtype=np.float64)

    for tr_i, va_i in skf.split(X, y_int):
        clf = LogisticRegression(C=4.0, class_weight="balanced", solver="lbfgs", max_iter=1000)
        clf.fit(X[tr_i], y_int[tr_i])
        oof_probs[va_i] = clf.predict_proba(X[va_i])

    pred_int = np.argmax(oof_probs, axis=1)
    pred_intent = np.array([classes[i] for i in pred_int])
    pred_queue = np.array([i2q[c] for c in pred_intent])
    p_given = oof_probs[np.arange(len(y_int)), y_int]
    p_pred = np.max(oof_probs, axis=1)

    class_thresholds = np.array([float(np.mean(oof_probs[y_int == c, c])) for c in range(len(classes))])
    suspected_noise = (pred_int != y_int) & (p_pred >= class_thresholds[pred_int] * 0.85) & (p_given < 0.30)

    cross_queue_pairs: Counter[str] = Counter()
    same_queue_pairs: Counter[str] = Counter()
    queue_confusion: Counter[str] = Counter()
    intent_cross_errors: Counter[str] = Counter()

    for i in range(len(train_df)):
        if pred_intent[i] != y_intent[i]:
            if pred_queue[i] != y_queue[i]:
                cross_queue_pairs[f"{y_intent[i]} ({y_queue[i]}) -> {pred_intent[i]} ({pred_queue[i]})"] += 1
                queue_confusion[f"{y_queue[i]} -> {pred_queue[i]}"] += 1
                intent_cross_errors[f"{y_intent[i]} [{y_queue[i]}]"] += 1
            else:
                same_queue_pairs[f"{y_intent[i]} -> {pred_intent[i]} ({y_queue[i]})"] += 1

    # Also sample 50 random training rows (seed=42) with their OOF predictions for Data Audit Section 6
    rng = np.random.default_rng(seed)
    sample_idx = sorted(rng.choice(len(train_df), size=50, replace=False).tolist())
    sample_50 = [
        {
            "id": str(train_df.iloc[idx]["id"]),
            "text": str(train_df.iloc[idx]["text"]),
            "intent": str(y_intent[idx]),
            "queue": str(y_queue[idx]),
            "oof_pred_intent": str(pred_intent[idx]),
            "oof_pred_queue": str(pred_queue[idx]),
            "p_given": round(float(p_given[idx]), 4),
            "p_pred": round(float(p_pred[idx]), 4),
        }
        for idx in sample_idx
    ]

    suspect_idx = np.where(suspected_noise & (pred_queue != y_queue))[0]
    order = suspect_idx[np.argsort(p_pred[suspect_idx])[::-1]][:15]
    noise_examples = [
        {
            "id": str(train_df.iloc[idx]["id"]),
            "text": str(train_df.iloc[idx]["text"]),
            "given_intent": str(y_intent[idx]),
            "given_queue": str(y_queue[idx]),
            "oof_pred_intent": str(pred_intent[idx]),
            "oof_pred_queue": str(pred_queue[idx]),
            "p_given": round(float(p_given[idx]), 4),
            "p_pred": round(float(p_pred[idx]), 4),
        }
        for idx in order
    ]

    audit = {
        "n_train": int(len(train_df)),
        "oof_intent_accuracy_pct": round(float(np.mean(pred_int == y_int)) * 100.0, 2),
        "oof_queue_accuracy_pct": round(float(np.mean(pred_queue == y_queue)) * 100.0, 2),
        "n_intent_disagreements": int(np.sum(pred_int != y_int)),
        "n_cross_queue_disagreements": int(np.sum(pred_queue != y_queue)),
        "n_within_queue_disagreements": int(np.sum((pred_int != y_int) & (pred_queue == y_queue))),
        "suspected_label_noise_count": int(np.sum(suspected_noise)),
        "suspected_label_noise_pct": round(float(np.mean(suspected_noise)) * 100.0, 2),
        "top_cross_queue_intent_confusions": [{"pair": k, "count": int(v)} for k, v in cross_queue_pairs.most_common(20)],
        "top_within_queue_intent_confusions": [{"pair": k, "count": int(v)} for k, v in same_queue_pairs.most_common(10)],
        "top_queue_confusions": [{"pair": k, "count": int(v)} for k, v in queue_confusion.most_common(15)],
        "most_cross_queue_confused_intents": [{"intent": k, "cross_queue_errors": int(v)} for k, v in intent_cross_errors.most_common(15)],
        "high_confidence_cross_queue_suspects": noise_examples,
        "random_50_label_audit_seed42": sample_50,
    }

    RESULTS_VAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_VAL_DIR / "oof_noise_audit.json"
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(audit, f, indent=2)
        f.write("\n")

    print(
        f"[OK] Train-only OOF audit: intent_acc={audit['oof_intent_accuracy_pct']}%, "
        f"queue_acc={audit['oof_queue_accuracy_pct']}%, "
        f"suspected_noise={audit['suspected_label_noise_count']} ({audit['suspected_label_noise_pct']}%)"
    )
    return audit


def export_top30_val_misroutes(n_target: int = 30) -> pd.DataFrame:
    """Export top-30 highest-confidence auto-routed misroutes from Stage 2 baseline_before.

    Fixed selection rule (docs/ERROR_TAGS.md):
      All auto-routed fraud misses first, then auto-routed OUT_OF_SCOPE misroutes,
      then remaining auto-routed misroutes sorted by descending confidence (top 30).
    """
    val_df = pd.read_csv(SPLITS_DIR / "val.csv")
    preds_df = pd.read_csv(RESULTS_VAL_DIR / "baseline_before.csv").rename(columns={"queue": "predicted_queue"})
    merged = val_df.merge(preds_df, on="id", how="inner")

    mis = merged[(merged["predicted_queue"] != "HUMAN") & (merged["predicted_queue"] != merged["queue"])].copy()
    mis["priority"] = np.where(
        mis["queue"] == "FRAUD",
        0,
        np.where(mis["queue"] == OOS_LABEL, 1, 2),
    )
    mis = mis.sort_values(["priority", "confidence"], ascending=[True, False]).head(n_target)

    rows: List[Dict[str, Any]] = []
    for _, r in mis.iterrows():
        gq = str(r["queue"])
        pq = str(r["predicted_queue"])
        tag = "fraud_signal_missed" if gq == "FRAUD" else ("oos_as_banking" if gq == OOS_LABEL else "two_queues")
        rows.append(
            {
                "id": str(r["id"]),
                "text": str(r["text"]),
                "gold_queue": gq,
                "predicted_queue": pq,
                "confidence": round(float(r["confidence"]), 4),
                "cause_tag": tag,
                "note": f"intent={r['intent']}; pending manual audit refinement",
                "reviewer": "Role 3 / Role 4",
            }
        )

    out_df = pd.DataFrame(rows)
    out_path = DOCS_DIR / "ERROR_SHEET.csv"
    out_df.to_csv(out_path, index=False, lineterminator="\n")
    print(f"[OK] Exported {len(out_df)} top-confidence validation misroutes to {out_path}")
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 4 error analysis & train-only OOF noise audit")
    parser.add_argument("--skip-oof", action="store_true")
    parser.add_argument("--skip-sheet", action="store_true")
    args = parser.parse_args()

    if not args.skip_oof:
        run_train_oof_audit()
    if not args.skip_sheet:
        export_top30_val_misroutes(n_target=30)


if __name__ == "__main__":
    main()
