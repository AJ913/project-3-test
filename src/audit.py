"""Numbers for docs/DATA_AUDIT.md. Reads Banking77 train, the split and the
frozen test's queue mix (labels only, no texts used for any decision).

    python src/audit.py > results/audit.txt
"""
import csv
import random
import re
from collections import Counter, defaultdict

from settings import AUDIT_SAMPLE, CLIENT, DATA, RAW, SEED, SPLITS
from text import norm


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def pct(c, n):
    return f"{c} ({c / n:.1%})"


def main():
    imap = {r["intent"]: r["queue"] for r in read(CLIENT / "intent_to_queue.csv")}
    raw = read(RAW / "banking77_train.csv")
    test = read(RAW / "banking77_test.csv")
    clinc_rows = None
    print(f"## Sources\nBanking77 train rows {len(raw)}, test rows {len(test)}")

    print("\n## Counts per intent (Banking77 train)")
    ic = Counter(r["category"] for r in raw)
    print("Smallest 5:", ", ".join(f"{i} {c}" for i, c in sorted(ic.items(), key=lambda x: x[1])[:5]))
    print("Largest 5:", ", ".join(f"{i} {c}" for i, c in sorted(ic.items(), key=lambda x: -x[1])[:5]))
    print(f"Intents {len(ic)}; min {min(ic.values())}, median {sorted(ic.values())[38]}, max {max(ic.values())}")

    print("\n## Queue mix: Banking77 train vs frozen test")
    qc = Counter(imap[r["category"]] for r in raw)
    fz = Counter(r["queue"] for r in read(DATA / "frozen_test.csv"))
    nint = Counter(imap.values())
    nfz = sum(fz.values())
    print(f"{'queue':12s}{'intents':>8s}{'train':>8s}{'train %':>9s}{'frozen':>8s}{'frozen %':>10s}")
    for q in ["FRAUD", "CARDS", "CHARGES", "TRANSFERS", "TOPUPS", "ACCOUNT", "CASH", "OUT_OF_SCOPE"]:
        print(f"{q:12s}{nint.get(q, 0):8d}{qc.get(q, 0):8d}{qc.get(q, 0) / len(raw):9.1%}{fz.get(q, 0):8d}{fz.get(q, 0) / nfz:10.1%}")

    print("\n## Message length in words (Banking77 train)")
    lens = sorted(len(r["text"].split()) for r in raw)
    n = len(lens)
    print(f"min {lens[0]}, median {lens[n // 2]}, 95th pct {lens[int(n * 0.95)]}, max {lens[-1]}, mean {sum(lens) / n:.1f}")
    by_len = sorted(raw, key=lambda r: len(r["text"].split()))
    print("Shortest 5:")
    for r in by_len[:5]:
        print(f"  [{r['category']}] {r['text']}")
    print("Longest 5 (first 120 chars):")
    for r in by_len[-5:]:
        print(f"  [{r['category']}, {len(r['text'].split())} words] {r['text'][:120]}")

    print("\n## Repeats and conflicts (after normalising like client/accept.py)")
    groups = defaultdict(list)
    for r in raw:
        groups[norm(r["text"])].append(r["category"])
    rep = {k: v for k, v in groups.items() if len(v) > 1}
    extra = sum(len(v) - 1 for v in rep.values())
    conf = {k: v for k, v in rep.items() if len(set(v)) > 1}
    print(f"Distinct normalised texts {len(groups)}; texts that repeat {len(rep)}; extra rows {extra}")
    print(f"Texts with two different intents: {len(conf)}")
    for k, v in list(conf.items())[:10]:
        qs = {imap[i] for i in v}
        print(f"  '{k}' -> {sorted(set(v))}  queues {sorted(qs)}")
    cross = sum(1 for v in conf.values() if len({imap[i] for i in v}) > 1)
    print(f"Conflicts that also cross queues: {cross}")

    print("\n## Split")
    tr, va = read(SPLITS / "train.csv"), read(SPLITS / "val.csv")
    vq = Counter(r["queue"] for r in va)
    tq = Counter(r["queue"] for r in tr)
    print(f"train {len(tr)}  val {len(va)}")
    for q in sorted(set(tq) | set(vq)):
        print(f"  {q:12s} train {tq.get(q, 0):5d}  val {vq.get(q, 0):4d}")
    print(f"Intents in val: {len({r['intent'] for r in va}) - 1} of 77 (plus out_of_scope)")

    print(f"\n## {AUDIT_SAMPLE}-message read sample (seed {SEED}, from data/splits/train.csv)")
    rng = random.Random(SEED)
    for r in rng.sample(tr, AUDIT_SAMPLE):
        print(f"  {r['id']}\t{r['queue']}\t{r['intent']}\t{r['text']}")

    print("\n## Indian context in Banking77 train (rows containing the term, case-insensitive)")
    terms = ["upi", "rupee", "rs", "inr", "₹", "kyc", "aadhaar", "pan card", "paytm", "gpay", "phonepe", "neft",
             "imps", "rtgs", "ifsc", "otp", "lakh", "crore", "hai", "nahi", "kya", "paisa",
             "pound", "euro", "gbp", "sepa", "uk", "dollar"]
    for t in terms:
        pat = re.compile(r"(?<![a-z])" + re.escape(t) + r"(?![a-z])", re.IGNORECASE)
        print(f"  {t:10s}{sum(bool(pat.search(r['text'])) for r in raw):6d}")


if __name__ == "__main__":
    main()
