"""Model alternatives for DEC-004, each scored at the chosen operating point.

    python src/ablate.py

Writes results/val/baseline_<variant>.csv; score each with client/accept.py score.
"""
import csv

from baseline import decide, known_words, load_op, queue_probs, read, train
from settings import BASELINE, MODELS, RESULTS, SPLITS

VARIANTS = {
    "queues": {**BASELINE, "target": "queue"},          # train on 7 queues, not 77 intents
    "no_oos": {**BASELINE, "use_oos_train": False},     # no out-of-scope training messages
    "unigram": {**BASELINE, "ngram_range": (1, 1)},     # single words only
}


def main():
    op = load_op()
    val = read(SPLITS / "val.csv")
    for name, cfg in VARIANTS.items():
        bundle = train(cfg, MODELS / f"ablate_{name}.pkl")
        if cfg["target"] == "queue":
            bundle["intent_to_queue"] = {c: c for c in bundle["model"].classes_}
        probs = queue_probs(bundle, [r["text"] for r in val])
        out = RESULTS / "val" / f"baseline_{name}.csv"
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "queue", "confidence"])
            for r, p in zip(val, probs):
                q, c = decide(p, op, known_words(bundle, r["text"]) > 0)
                w.writerow([r["id"], q, f"{c:.4f}"])
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
