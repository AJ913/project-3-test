"""Role 1: Data & Leakage-Prevention Pipeline (aligned with unmodified client/).

Responsibilities:
  1. Duplicate-grouped 77-intent stratified 80/20 split of Banking77 train
     using the exact text normalizer from client/accept.py.
  2. Attach the mandatory 100 CLINC150 out-of-scope validation messages from
     data/oos_val.csv (queue = OUT_OF_SCOPE) to data/splits/val.csv.
  3. Write data/splits/split_manifest.json with seeds, length stats, duplicate
     stats, Indian-domain term counts, and hashes for docs/DATA_AUDIT.md.
  4. Write an empty human-collection template at data/field_b_template.csv
     (never generates synthetic/fake Field Sample B messages).
  5. If real human-collected data/field_b.csv exists, run client/accept.py agree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
CLIENT_DIR = ROOT / "client"
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SPLITS_DIR = DATA_DIR / "splits"

SPLIT_SEED = 42
N_FOLDS = 5  # Fold 0 -> ~20% Val, Folds 1..4 -> ~80% Train


def normalize_text(text: str) -> str:
    """Matches client/accept.py norm() character-for-character."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(text).lower())).strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_splits(seed: int = SPLIT_SEED) -> Dict[str, Any]:
    b77_train_path = RAW_DIR / "banking77_train.csv"
    oos_val_path = DATA_DIR / "oos_val.csv"
    oos_train_path = DATA_DIR / "oos_train.csv"
    intent_map_path = CLIENT_DIR / "intent_to_queue.csv"

    for p in (b77_train_path, oos_val_path, oos_train_path, intent_map_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {p}. Run `python client/build_data.py` first."
            )

    intent_map_df = pd.read_csv(intent_map_path)
    intent_to_queue = dict(zip(intent_map_df["intent"], intent_map_df["queue"]))

    df = pd.read_csv(b77_train_path)
    df = df.rename(columns={"category": "intent"})
    df["queue"] = df["intent"].map(intent_to_queue)
    df["source"] = "banking77_train"
    df["norm_text"] = df["text"].astype(str).map(normalize_text)

    # Message length audit (words)
    word_lens = df["text"].astype(str).map(lambda s: len(s.split()))
    shortest_idx = word_lens.nsmallest(5).index.tolist()
    longest_idx = word_lens.nlargest(5).index.tolist()

    # Duplicate & conflict audit inside Banking77 train
    exact_dup_count = int(df["text"].duplicated().sum())
    norm_dup_count = int(df["norm_text"].duplicated().sum())
    group_sizes = df.groupby("norm_text").size()
    multi_groups = group_sizes[group_sizes > 1]
    group_intent_nunique = df.groupby("norm_text")["intent"].nunique()
    group_queue_nunique = df.groupby("norm_text")["queue"].nunique()
    conflicting_intent_groups = int((group_intent_nunique > 1).sum())
    conflicting_queue_groups = int((group_queue_nunique > 1).sum())

    # Count Indian banking terms in Banking77 train (for docs/DATA_AUDIT.md Section 7)
    all_lower = df["text"].astype(str).str.lower()
    indian_terms = [
        "upi", "imps", "neft", "rtgs", "ifsc", "rupay", "rupee", "rupees",
        "inr", "aadhaar", "aadhar", "kyc", "otp", "pan", "gpay", "paytm", "phonepe",
    ]
    indian_term_counts = {
        term: int(all_lower.str.contains(rf"\b{re.escape(term)}\b", regex=True).sum())
        for term in indian_terms
    }

    # Group by normalized text before splitting so no normalized text spans Train & Val
    unique_norms = {t: idx for idx, t in enumerate(df["norm_text"].unique())}
    groups = df["norm_text"].map(unique_norms).to_numpy()
    y_intent = df["intent"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    train_idx, val_idx = next(sgkf.split(df, y_intent, groups))

    train_df = df.iloc[train_idx][["text", "queue", "intent", "source"]].reset_index(drop=True)
    train_df.insert(0, "id", [f"TR{i:04d}" for i in range(1, len(train_df) + 1)])

    val_b77_df = df.iloc[val_idx][["text", "queue", "intent", "source"]].reset_index(drop=True)

    # Verify zero normalized overlap between train and val
    tr_norm_set = set(train_df["text"].astype(str).map(normalize_text))
    va_norm_set = set(val_b77_df["text"].astype(str).map(normalize_text))
    assert len(tr_norm_set & va_norm_set) == 0, "Leakage detected between train and val!"

    # Attach mandatory 100 CLINC150 oos_val examples (queue = OUT_OF_SCOPE)
    oos_val_raw = pd.read_csv(oos_val_path)
    oos_val_df = pd.DataFrame(
        {
            "text": oos_val_raw["text"].astype(str),
            "queue": oos_val_raw["queue"].astype(str),
            "intent": "out_of_scope",
            "source": "clinc150_oos_val",
        }
    )

    val_df = pd.concat([val_b77_df, oos_val_df], ignore_index=True)
    val_df.insert(0, "id", [f"V{i:04d}" for i in range(1, len(val_df) + 1)])

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    train_out = SPLITS_DIR / "train.csv"
    val_out = SPLITS_DIR / "val.csv"
    train_df.to_csv(train_out, index=False, lineterminator="\n")
    val_df.to_csv(val_out, index=False, lineterminator="\n")

    # Write clean empty collection template for real human Field Sample B (no synthetic rows!)
    tpl_path = DATA_DIR / "field_b_template.csv"
    tpl_path.write_text("id,text,label_1,label_2,queue\n", encoding="utf-8", newline="\n")

    intent_counts_all = df["intent"].value_counts()
    intent_counts_train = train_df["intent"].value_counts()
    intent_counts_val = val_b77_df["intent"].value_counts()

    manifest: Dict[str, Any] = {
        "seed": seed,
        "splitter": f"StratifiedGroupKFold(n_splits={N_FOLDS}, fold=0, group=accept_norm_text, stratify=77_intents)",
        "counts": {
            "banking77_total": int(len(df)),
            "train_b77": int(len(train_df)),
            "val_b77": int(len(val_b77_df)),
            "val_oos": int(len(oos_val_df)),
            "val_total": int(len(val_df)),
            "oos_train_optional": int(len(pd.read_csv(oos_train_path))),
        },
        "message_length_words": {
            "min": int(word_lens.min()),
            "median": float(np.median(word_lens)),
            "p95": float(np.percentile(word_lens, 95)),
            "max": int(word_lens.max()),
            "five_shortest": [
                {"words": int(word_lens.iloc[i]), "intent": str(df.iloc[i]["intent"]), "text": str(df.iloc[i]["text"])}
                for i in shortest_idx
            ],
            "five_longest": [
                {"words": int(word_lens.iloc[i]), "intent": str(df.iloc[i]["intent"]), "text": str(df.iloc[i]["text"])[:160]}
                for i in longest_idx
            ],
        },
        "duplicate_audit": {
            "exact_duplicates_in_b77_train": exact_dup_count,
            "normalized_duplicates_in_b77_train": norm_dup_count,
            "multi_row_normalized_groups": int(len(multi_groups)),
            "conflicting_intent_groups": conflicting_intent_groups,
            "conflicting_queue_groups": conflicting_queue_groups,
            "train_val_normalized_overlap": 0,
        },
        "intent_counts": {
            "smallest_5": {k: int(v) for k, v in intent_counts_all.tail(5).items()},
            "largest_5": {k: int(v) for k, v in intent_counts_all.head(5).items()},
            "train_min_median_max": [
                int(intent_counts_train.min()),
                float(np.median(intent_counts_train)),
                int(intent_counts_train.max()),
            ],
            "val_min_median_max": [
                int(intent_counts_val.min()),
                float(np.median(intent_counts_val)),
                int(intent_counts_val.max()),
            ],
        },
        "queue_distribution": {
            "raw_b77_train": {k: int(v) for k, v in df["queue"].value_counts().sort_index().items()},
            "train": {k: int(v) for k, v in train_df["queue"].value_counts().sort_index().items()},
            "val": {k: int(v) for k, v in val_df["queue"].value_counts().sort_index().items()},
        },
        "indian_term_counts_in_b77_train": indian_term_counts,
        "sha256": {
            "train.csv": sha256_file(train_out),
            "val.csv": sha256_file(val_out),
        },
    }

    manifest_path = SPLITS_DIR / "split_manifest.json"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")

    print(
        f"[OK] Built leak-free splits: train={len(train_df)} B77, "
        f"val={len(val_b77_df)} B77 + {len(oos_val_df)} OUT_OF_SCOPE = {len(val_df)}"
    )
    print(
        f"[OK] Grouped {norm_dup_count} normalized duplicates across {len(multi_groups)} groups "
        f"(conflicting intent groups={conflicting_intent_groups}, queue groups={conflicting_queue_groups})."
    )
    return manifest


def check_field_b_if_present() -> None:
    fb = DATA_DIR / "field_b.csv"
    if fb.exists():
        print(f"[INFO] Running client/accept.py agree on {fb} ...")
        subprocess.run(
            [sys.executable, str(CLIENT_DIR / "accept.py"), "agree", "--file", str(fb)],
            cwd=ROOT,
            check=True,
        )
    else:
        print(
            "[INFO] data/field_b.csv not present yet (awaiting real human-written messages "
            "from outside the team). Template ready at data/field_b_template.csv."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build leak-free splits and verify Field B agreement")
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()

    build_splits(seed=args.seed)
    subprocess.run(
        [
            sys.executable,
            str(CLIENT_DIR / "accept.py"),
            "leaks",
            "--train",
            str(SPLITS_DIR / "train.csv"),
            "--val",
            str(SPLITS_DIR / "val.csv"),
        ],
        cwd=ROOT,
        check=True,
    )
    check_field_b_if_present()


if __name__ == "__main__":
    main()
