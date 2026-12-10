"""Stopword removal: a separate experiment on the baseline (DEC-011, DEC-012). The
main models in src/baseline.py and src/neural.py do NOT remove stopwords.

    python src/stopwords.py            # trains the baseline without stopwords, writes predictions on validation and field A
    python src/stopwords.py --show     # prints the stopword list and the words it never removes

Rule (DEC-012): the stopword list NEVER contains a negation or a word that carries
a fraud or urgency signal. It is scikit-learn's English list minus every word in
NEVER_REMOVE below, so "There is a payment I did not make" keeps "not", and
"I don't recognise this" keeps its meaning. The variant is the chosen baseline
(src/settings.py BASELINE) scored at the same operating point (baseline_v1), so
stopword removal is the only change.
"""
import argparse
import csv

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from baseline import decide, known_words, load_op, queue_probs, read, train
from settings import BASELINE, DATA, MODELS, RESULTS, SPLITS
from text import norm

# Words that are never stopwords, whatever list they come from.
NEGATIONS = {"not", "no", "never", "nor", "none", "nothing", "nobody", "nowhere", "neither",
             "cannot", "cant", "dont", "didnt", "doesnt", "isnt", "wasnt", "wont", "without"}
PRONOUNS = {"i", "me", "my", "myself"}                        # "I did not make", "my card"
SIGNALS = {"someone", "anyone", "somebody", "again", "already", "still", "yet"}  # "someone used my card", "still not arrived"
NEVER_REMOVE = NEGATIONS | PRONOUNS | SIGNALS

STOPWORDS = {"safe": sorted(set(ENGLISH_STOP_WORDS) - NEVER_REMOVE)}
assert not NEVER_REMOVE & set(STOPWORDS["safe"]), "a protected word slipped into the stopword list"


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
        words = STOPWORDS["safe"]
        print(f"Stopwords removed ({len(words)}): {', '.join(words)}\n")
        print(f"Never removed ({len(NEVER_REMOVE)}): {', '.join(sorted(NEVER_REMOVE))}\n")
        print("Example:", remove_stopwords("There is a payment on my card that I did not make", set(words)))
        return
    for name in STOPWORDS:
        run(name)


if __name__ == "__main__":
    main()
