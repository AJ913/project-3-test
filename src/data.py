"""Build the fixed, leak-free split of Banking77 train.

    python src/data.py

Writes data/splits/train.csv and data/splits/val.csv (columns id,text,queue,intent,source).

Rules (see docs/DATA_AUDIT.md and docs/DECISIONS.md DEC-001, DEC-002):
1. Apply the client's official map, client/intent_to_queue.csv.
2. Group messages by normalised text, so a repeated text never sits on both sides.
3. Drop every training text that also appears in the frozen test, field sample A
   or field sample B, so nothing we score on was seen in training.
4. Stratify by intent: about VAL_FRACTION of each intent's groups go to validation,
   chosen with a fixed seed.
5. Validation also holds the 100 CLINC150 out-of-scope messages (data/oos_val.csv),
   as the brief requires. data/oos_train.csv is left out of training for now.
"""
import csv
import random
from collections import defaultdict

from settings import CLIENT, DATA, RAW, SEED, SPLITS, VAL_FRACTION
from text import norm


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, header):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def load_banking77_train():
    intent_to_queue = {r["intent"]: r["queue"] for r in read_csv(CLIENT / "intent_to_queue.csv")}
    rows = read_csv(RAW / "banking77_train.csv")
    return [{"text": r["text"], "intent": r["category"], "queue": intent_to_queue[r["category"]]} for r in rows]


def held_out_texts():
    """Normalised texts of every set we score on but must never train on."""
    texts = set()
    for name in ["frozen_test.csv", "field_a.csv", "field_b.csv", "oos_val.csv"]:
        p = DATA / name
        if p.exists():
            texts |= {norm(r["text"]) for r in read_csv(p)}
    return texts


def build_split():
    rows = load_banking77_train()
    blocked = held_out_texts()
    kept = [r for r in rows if norm(r["text"]) not in blocked]
    dropped = len(rows) - len(kept)

    # One group per normalised text; a group goes wholly to train or to val.
    groups = defaultdict(list)
    for i, r in enumerate(kept):
        groups[norm(r["text"])].append(i)

    # A group's intent is the intent of its first row (conflicts are reported by src/audit.py).
    by_intent = defaultdict(list)
    for key, idx in groups.items():
        by_intent[kept[idx[0]]["intent"]].append(key)

    rng = random.Random(SEED)
    val_keys = set()
    for intent in sorted(by_intent):
        keys = sorted(by_intent[intent])
        rng.shuffle(keys)
        val_keys |= set(keys[: round(len(keys) * VAL_FRACTION)])

    train, val = [], []
    for r in kept:
        (val if norm(r["text"]) in val_keys else train).append(r)

    train = [{"id": f"TR{n:05d}", **r, "source": "banking77_train"} for n, r in enumerate(train, 1)]
    val = [{"id": f"V{n:05d}", **r, "source": "banking77_train"} for n, r in enumerate(val, 1)]
    oos = read_csv(DATA / "oos_val.csv")
    val += [{"id": f"VO{n:03d}", "text": r["text"], "intent": "out_of_scope", "queue": r["queue"],
             "source": "clinc150_oos_val"} for n, r in enumerate(oos, 1)]

    header = ["id", "text", "queue", "intent", "source"]
    write_csv(SPLITS / "train.csv", train, header)
    write_csv(SPLITS / "val.csv", val, header)
    print(f"Banking77 train: {len(rows)} rows; dropped {dropped} whose text is in a held-out set")
    print(f"train.csv {len(train)} rows   val.csv {len(val)} rows "
          f"({len(val) - len(oos)} Banking77 + {len(oos)} out of scope)   seed {SEED}")


if __name__ == "__main__":
    build_split()
