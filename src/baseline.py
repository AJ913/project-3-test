"""TF-IDF plus logistic regression baseline.

    python src/baseline.py train                 # fit on data/splits/train.csv, save models/baseline.pkl
    python src/baseline.py probs IN.csv OUT.csv  # queue probabilities for any file with id,text
    python src/baseline.py predict IN.csv OUT.csv [--op NAME]  # id,queue,confidence at an operating point
    add --v2 to any command for the one change (DEC-010), saved as models/baseline_v2.pkl

The model scores the 77 intents (plus OUT_OF_SCOPE when oos_train is used);
a queue's probability is the sum over its intents. The operating point
(config/operating_point.json) turns probabilities into a queue or HUMAN.
"""
import argparse
import csv
import json
import pickle
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from settings import BASELINE, BASELINE_V2, CLIENT, DATA, MODELS, OPERATING_POINT, SEED, SPLITS
from text import norm

QUEUES = ["FRAUD", "CARDS", "CHARGES", "TRANSFERS", "TOPUPS", "ACCOUNT", "CASH"]
OOS = "OUT_OF_SCOPE"


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def train(cfg=BASELINE, out=MODELS / "baseline.pkl"):
    rows = read(SPLITS / "train.csv")
    texts = [norm(r["text"]) for r in rows]
    labels = [r[cfg["target"]] for r in rows]
    if cfg["use_oos_train"]:
        oos = read(DATA / "oos_train.csv")
        texts += [norm(r["text"]) for r in oos]
        labels += ["out_of_scope" if cfg["target"] == "intent" else OOS] * len(oos)
    model = make_pipeline(
        TfidfVectorizer(ngram_range=cfg["ngram_range"], min_df=cfg["min_df"], sublinear_tf=cfg["sublinear_tf"]),
        LogisticRegression(C=cfg["C"], max_iter=cfg["max_iter"], random_state=SEED),
    )
    oos_label = "out_of_scope" if cfg["target"] == "intent" else OOS
    weights = [cfg.get("oos_weight", 1.0) if l == oos_label else 1.0 for l in labels]
    model.fit(texts, labels, logisticregression__sample_weight=weights)
    imap = {r["intent"]: r["queue"] for r in read(CLIENT / "intent_to_queue.csv")}
    imap["out_of_scope"] = OOS
    bundle = {"model": model, "intent_to_queue": imap, "config": cfg}
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(bundle, f)
    print(f"Trained on {len(texts)} messages, {len(set(labels))} classes; saved {out}")
    return bundle


def load(path=MODELS / "baseline.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


def queue_probs(bundle, texts):
    """One dict per text: probability of each queue (and OUT_OF_SCOPE), summed over intents."""
    model, imap = bundle["model"], bundle["intent_to_queue"]
    classes = model.classes_
    out = []
    for row in model.predict_proba([norm(t) for t in texts]):
        p = {q: 0.0 for q in QUEUES + [OOS]}
        for c, v in zip(classes, row):
            p[imap.get(c, c)] += v
        out.append(p)
    return out


def known_words(bundle, text):
    vocab = bundle["model"].named_steps["tfidfvectorizer"].vocabulary_
    return sum(w in vocab for w in norm(text).split())


def decide(p, op, has_words=True):
    """Queue or HUMAN, and the confidence, from queue probabilities and an operating point.
    Guardrails: no known words -> HUMAN; OUT_OF_SCOPE on top -> HUMAN;
    fraud doubt (FRAUD prob >= fraud_threshold but FRAUD not confidently on top) -> HUMAN."""
    best = max(QUEUES, key=lambda q: p[q])
    conf = p[best]
    if not has_words:
        return "HUMAN", conf
    if p[OOS] >= conf:
        return "HUMAN", p[OOS]
    if best == "FRAUD":
        return ("FRAUD" if conf >= op["fraud_route_threshold"] else "HUMAN"), conf
    if p["FRAUD"] >= op["fraud_threshold"]:
        return "HUMAN", conf
    return (best if conf >= op["threshold"] else "HUMAN"), conf


def load_op(name=None):
    ops = json.loads(OPERATING_POINT.read_text(encoding="utf-8"))
    return ops["points"][name or ops["chosen"]]


def write_probs(src, dst, bundle):
    rows = read(src)
    probs = queue_probs(bundle, [r["text"] for r in rows])
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "known_words"] + QUEUES + [OOS])
        for r, p in zip(rows, probs):
            w.writerow([r["id"], known_words(bundle, r["text"])] + [f"{p[q]:.6f}" for q in QUEUES + [OOS]])
    print(f"Wrote queue probabilities for {len(rows)} messages to {dst}")


def write_predictions(src, dst, bundle, op):
    rows = read(src)
    probs = queue_probs(bundle, [r["text"] for r in rows])
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "queue", "confidence"])
        for r, p in zip(rows, probs):
            q, c = decide(p, op, known_words(bundle, r["text"]) > 0)
            w.writerow([r["id"], q, f"{c:.4f}"])
    print(f"Wrote {len(rows)} predictions to {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "probs", "predict"])
    ap.add_argument("src", nargs="?")
    ap.add_argument("dst", nargs="?")
    ap.add_argument("--op", help="operating point name in config/operating_point.json")
    ap.add_argument("--v2", action="store_true", help="the one change (DEC-010): models/baseline_v2.pkl")
    a = ap.parse_args()
    path = MODELS / ("baseline_v2.pkl" if a.v2 else "baseline.pkl")
    if a.cmd == "train":
        train(BASELINE_V2 if a.v2 else BASELINE, path)
    elif a.cmd == "probs":
        write_probs(a.src, a.dst, load(path))
    else:
        write_predictions(a.src, a.dst, load(path), load_op(a.op))


if __name__ == "__main__":
    sys.exit(main())
