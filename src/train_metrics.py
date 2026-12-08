"""Metrics on the TRAINING set, next to the same metrics on validation, for every shipped model.

    python src/train_metrics.py      # writes results/train/<system>.csv, results/train_metrics.json, results/train_metrics.md

Until now the only training-set number was the neural model's cross-entropy loss per
epoch (results/neural_loss.csv). This adds, for train and validation:

  intent accuracy        share of messages whose top intent is the labelled intent (no threshold)
  queue accuracy         share whose top queue is the labelled queue (no threshold)
  macro F1 (queues)      F1 averaged over the 7 queues, so small queues count as much as big ones
  fraud recall           share of fraud messages whose top queue is FRAUD
  the bank's five terms  at each model's operating point, scored by client/accept.py

and one new metric:

  Fraud Safety Rate (FSR)  share of fraud messages that end up in FRAUD or with a person (HUMAN)
                           at the operating point, i.e. NOT waiting in a wrong queue. It is the
                           bank's first term turned into a rate a reader can compare across sets.
  Generalisation gap       train minus validation for each metric. A large gap means the model
                           has memorised training messages (overfitting).

Training-set numbers are always optimistic, because the model has seen these messages; they are
used only to measure the gap, never to choose a setting.
"""
import csv
import json
import subprocess
import sys

from settings import RESULTS, ROOT, SPLITS

QUEUES = ["FRAUD", "CARDS", "CHARGES", "TRANSFERS", "TOPUPS", "ACCOUNT", "CASH"]


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def macro_f1(gold, pred):
    f1s = []
    for q in QUEUES:
        tp = sum(g == q and p == q for g, p in zip(gold, pred))
        fp = sum(g != q and p == q for g, p in zip(gold, pred))
        fn = sum(g == q and p != q for g, p in zip(gold, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s)


def model_outputs(system, rows):
    """Top intent, top queue, decided queue and confidence for each row."""
    texts = [r["text"] for r in rows]
    if system == "baseline":
        import baseline as m
        bundle = m.load()
        classes = bundle["model"].classes_
        proba = bundle["model"].predict_proba([__import__("text").norm(t) for t in texts])
        top_intent = [classes[i] for i in proba.argmax(axis=1)]
        qp = m.queue_probs(bundle, texts)
        known = [m.known_words(bundle, t) for t in texts]
        op = m.load_op("baseline_v1")
    else:
        import torch
        import neural as m
        net, meta = m.load()
        ids, off = m.encode(texts, net.vocab)
        with torch.no_grad():
            logits = net(ids, off)
        top_intent = [meta["classes"][i] for i in logits.argmax(dim=1).tolist()]
        qp = m.queue_probs(net, meta, texts)
        known = [m.known_words(net, t) for t in texts]
        op = m.load_op("neural_v1")
    from baseline import decide
    decided = [decide(p, op, k > 0) for p, k in zip(qp, known)]
    top_queue = [max(QUEUES, key=p.get) for p in qp]
    return top_intent, top_queue, decided


def score_with_client(gold_path, pred_path, out_path):
    subprocess.run([sys.executable, str(ROOT / "client" / "accept.py"), "score", "--gold", str(gold_path),
                    "--pred", str(pred_path), "--out", str(out_path)], check=True, capture_output=True)
    return json.loads(out_path.read_text(encoding="utf-8"))


def metrics_for(system, split):
    rows = read(SPLITS / f"{split}.csv")
    rows_b77 = [r for r in rows if r["queue"] != "OUT_OF_SCOPE"]
    ti, tq, dec = model_outputs(system, rows)
    folder = RESULTS / split if split == "train" else RESULTS / "val"
    folder.mkdir(parents=True, exist_ok=True)
    pred_path = folder / f"{system}_metrics_preds.csv"
    with open(pred_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "queue", "confidence"])
        for r, (q, c) in zip(rows, dec):
            w.writerow([r["id"], q, f"{c:.4f}"])
    terms = score_with_client(SPLITS / f"{split}.csv", pred_path, folder / f"{system}_metrics.json")
    idx = [i for i, r in enumerate(rows) if r["queue"] != "OUT_OF_SCOPE"]
    gold_i = [rows[i]["intent"] for i in idx]
    gold_q = [rows[i]["queue"] for i in idx]
    pi = [ti[i] for i in idx]
    pq = [tq[i] for i in idx]
    fraud = [i for i in idx if rows[i]["queue"] == "FRAUD"]
    return {
        "messages": len(rows), "banking_messages": len(rows_b77),
        "intent_accuracy": sum(a == b for a, b in zip(gold_i, pi)) / len(idx),
        "queue_accuracy": sum(a == b for a, b in zip(gold_q, pq)) / len(idx),
        "macro_f1_queues": macro_f1(gold_q, pq),
        "fraud_recall": sum(tq[i] == "FRAUD" for i in fraud) / len(fraud),
        "fraud_safety_rate": sum(dec[i][0] in ("FRAUD", "HUMAN") for i in fraud) / len(fraud),
        "auto_routed": terms["auto"] / terms["n"],
        "misroutes_among_auto": terms["mis"] / terms["auto"] if terms["auto"] else 0.0,
        "cost_per_1000": terms["cost"],
        "fraud_missed": terms["fraud_missed"], "fraud_messages": terms["fraud"],
    }


def main():
    out = {}
    for system in ["baseline", "neural"]:
        tr, va = metrics_for(system, "train"), metrics_for(system, "val")
        gap = {k: tr[k] - va[k] for k in tr if isinstance(tr[k], float)}
        out[system] = {"train": tr, "val": va, "gap_train_minus_val": gap}
    (RESULTS / "train_metrics.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    pct = lambda v: f"{v:.1%}"
    lines = ["| Metric | Baseline train | Baseline val | Gap (train - val) | Neural train | Neural val | Gap (train - val) |", "|---|---|---|---|---|---|---|"]
    for k, fmt in [("intent_accuracy", pct), ("queue_accuracy", pct), ("macro_f1_queues", pct), ("fraud_recall", pct),
                   ("fraud_safety_rate", pct), ("auto_routed", pct), ("misroutes_among_auto", pct),
                   ("cost_per_1000", lambda v: f"Rs {v:,.0f}")]:
        b, n = out["baseline"], out["neural"]
        g = lambda s: (fmt(s["gap_train_minus_val"][k]) if fmt is pct else f"Rs {s['gap_train_minus_val'][k]:+,.0f}")
        lines.append(f"| {k} | {fmt(b['train'][k])} | {fmt(b['val'][k])} | {g(b)} | {fmt(n['train'][k])} | {fmt(n['val'][k])} | {g(n)} |")
    (RESULTS / "train_metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
