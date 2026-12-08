"""Stopword removal: a separate experiment on the baseline (DEC-011). The main
models in src/baseline.py and src/neural.py do NOT remove stopwords.

    python src/stopwords.py            # trains two stopword variants, writes predictions on validation and field A
    python src/stopwords.py --show     # prints both stopword lists

Two lists are compared:
  full : scikit-learn's standard English list (318 words), which includes
         negations such as not, no, never, nor, cannot.
  safe : the same list minus every negation and the words "me", "my", "i",
         because "I did not make this" is the core of a fraud message.
Each variant is the chosen baseline (src/settings.py BASELINE) with stopwords
removed before TF-IDF, scored at the same operating point (baseline_v1), so
stopwords are the only change.
"""
import argparse
import csv

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from baseline import decide, known_words, load_op, queue_probs, read, train
from settings import BASELINE, DATA, MODELS, RESULTS, SPLITS
from text import norm

NEGATIONS = {"not", "no", "never", "nor", "none", "nothing", "nobody", "nowhere", "neither",
             "cannot", "cant", "dont", "didnt", "doesnt", "isnt", "wasnt", "wont", "without"}
KEEP = NEGATIONS | {"i", "me", "my", "myself"}

STOPWORDS = {
    "full": sorted(ENGLISH_STOP_WORDS),
    "safe": sorted(set(ENGLISH_STOP_WORDS) - KEEP),
}


def remove_stopwords(text, words):
    """Normalise like client/accept.py, then drop every stopword."""
    return " ".join(w for w in norm(text).split() if w not in words)


def run(name):
    words = set(STOPWORDS[name])
    # Pre-clean the texts into temporary files, then point the baseline's training code at them.
    tmp = RESULTS / "val" / f"_tmp_{name}"
    tmp.mkdir(parents=True, exist_ok=True)
    for src, dst in [(SPLITS / "train.csv", tmp / "train.csv"), (DATA / "oos_train.csv", tmp / "oos_train.csv")]:
        rows = read(src)
        for r in rows:
            r["text"] = remove_stopwords(r["text"], words)
        with open(dst, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    import baseline, settings
    old = (baseline.SPLITS, baseline.DATA)
    baseline.SPLITS, baseline.DATA = tmp, tmp
    try:
        bundle = train(BASELINE, MODELS / f"baseline_stop_{name}.pkl")
    finally:
        baseline.SPLITS, baseline.DATA = old
    op = load_op("baseline_v1")
    for src, dst in [(SPLITS / "val.csv", RESULTS / "val" / f"baseline_stop_{name}.csv"),
                     (DATA / "field_a.csv", RESULTS / "field" / f"a_baseline_stop_{name}.csv")]:
        rows = read(src)
        clean = [remove_stopwords(r["text"], words) for r in rows]
        probs = queue_probs(bundle, clean)
        with open(dst, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "queue", "confidence"])
            for r, t, p in zip(rows, clean, probs):
                q, c = decide(p, op, known_words(bundle, t) > 0)
                w.writerow([r["id"], q, f"{c:.4f}"])
        print(f"Wrote {dst}")
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()
    if a.show:
        for name, words in STOPWORDS.items():
            print(f"{name} ({len(words)} words): {', '.join(words)}\n")
        print("Example:", remove_stopwords("There is a payment on my card that I did not make", set(STOPWORDS['full'])),
              "|", remove_stopwords("There is a payment on my card that I did not make", set(STOPWORDS['safe'])))
        return
    for name in STOPWORDS:
        run(name)


if __name__ == "__main__":
    main()
