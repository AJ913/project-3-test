"""The one data source for the 77-class benchmark.

Every model is trained, selected and tested on the same three partitions:

  train       data/splits/train.csv, Banking77 rows only (8,482). Repository A's
              grouped, intent-stratified split (seed 42, DEC-001/DEC-002): no training
              text also appears in validation, the test set or field sample A.
  validation  data/splits/val.csv, Banking77 rows only (1,495). Used for early
              stopping and any hyperparameter choice. Never the test set.
  test        data/frozen_test.csv, rows with source == "banking77_test" (3,080, 40 per
              intent). This is the official PolyAI Banking77 test set. Used once per model
              for the final numbers, never for tuning.

The CLINC150 out-of-scope rows in validation and the frozen test belong to the
7-queue routing application, not to the 77-class benchmark, and are excluded here.
Labels are the 77 upstream Banking77 intent strings, unchanged (including
"reverted_card_payment?"), indexed in sorted order.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
TRAIN_CSV = DATA / "splits" / "train.csv"
VAL_CSV = DATA / "splits" / "val.csv"
TEST_CSV = DATA / "frozen_test.csv"
TEST_SHA256 = "6f0c377fd64357efea5d4944f2467b506bc5f1dc2727f1149f512e2e615f3fc8"
NUM_CLASSES = 77


def norm(text: str) -> str:
    """Client scorer normalisation (client/accept.py): lower-case, non-alphanumerics to spaces."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", str(text).lower())).strip()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Split:
    texts: list[str]
    labels: list[str]
    ids: list[str]


@dataclass(frozen=True)
class Banking77Data:
    train: Split
    val: Split
    test: Split
    labels: list[str]          # the 77 intents, sorted; index = class id

    def y(self, split: Split) -> list[int]:
        idx = {c: i for i, c in enumerate(self.labels)}
        return [idx[l] for l in split.labels]


def _split(df: pd.DataFrame) -> Split:
    return Split(df["text"].astype(str).tolist(), df["intent"].astype(str).tolist(), df["id"].astype(str).tolist())


def load(check_hash: bool = True) -> Banking77Data:
    if check_hash and sha256(TEST_CSV) != TEST_SHA256:
        raise RuntimeError(f"{TEST_CSV} is not the client's copy (SHA-256 mismatch)")
    tr = pd.read_csv(TRAIN_CSV)
    va = pd.read_csv(VAL_CSV)
    te = pd.read_csv(TEST_CSV)
    tr = tr[tr["source"] == "banking77_train"]
    va = va[va["source"] == "banking77_train"]
    te = te[te["source"] == "banking77_test"]
    labels = sorted(tr["intent"].unique())
    if len(labels) != NUM_CLASSES:
        raise RuntimeError(f"expected 77 intents in training, found {len(labels)}")
    for name, df in (("validation", va), ("test", te)):
        unknown = set(df["intent"]) - set(labels)
        if unknown:
            raise RuntimeError(f"{name} has intents not in training: {sorted(unknown)}")
    return Banking77Data(_split(tr), _split(va), _split(te), labels)


def leakage_report(d: Banking77Data) -> dict:
    """Normalised-text overlap between partitions (all three must be 0)."""
    s = {k: {norm(t) for t in getattr(d, k).texts} for k in ("train", "val", "test")}
    return {
        "train_val": len(s["train"] & s["val"]),
        "train_test": len(s["train"] & s["test"]),
        "val_test": len(s["val"] & s["test"]),
    }
