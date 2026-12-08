"""PyTorch text classifier: mean of word embeddings, then one linear layer.

    python src/neural.py train                  # train, log losses, save models/neural_v1.pt and vocab
    python src/neural.py probs IN.csv OUT.csv   # queue probabilities (same format as the baseline)
    python src/neural.py predict IN.csv OUT.csv [--op NAME]

Stopping rule (src/settings.py NEURAL, written before training): keep the weights
of the epoch with the lowest validation loss; stop when validation loss has not
improved for `patience` epochs in a row, or at `max_epochs`.
Writes results/neural_loss.csv (train and validation loss every epoch).
"""
import argparse
import csv
import json
import random
from collections import Counter

import torch
from torch import nn

from baseline import OOS, QUEUES, decide, load_op, read
from settings import CLIENT, DATA, MODELS, NEURAL, RESULTS, SEED, SPLITS
from text import norm

UNK = "<unk>"
MODEL_PATH = MODELS / "neural_v1.pt"
VOCAB_PATH = MODELS / "neural_v1_vocab.json"
LOSS_PATH = RESULTS / "neural_loss.csv"


def tokens(text):
    return norm(text).split()


class MeanEmbed(nn.Module):
    def __init__(self, vocab_size, dim, n_classes):
        super().__init__()
        self.embed = nn.EmbeddingBag(vocab_size, dim, mode="mean")
        self.out = nn.Linear(dim, n_classes)

    def forward(self, ids, offsets):
        return self.out(self.embed(ids, offsets))


def encode(texts, vocab):
    """Flat id list and offsets for nn.EmbeddingBag. An empty message becomes one <unk>."""
    ids, offsets = [], []
    for t in texts:
        offsets.append(len(ids))
        ids.extend([vocab.get(w, 0) for w in tokens(t)] or [0])
    return torch.tensor(ids, dtype=torch.long), torch.tensor(offsets, dtype=torch.long)


def labelled(rows_train, cfg):
    texts = [r["text"] for r in rows_train]
    labels = [r["intent"] for r in rows_train]
    if cfg["use_oos_train"]:
        oos = read(DATA / "oos_train.csv")
        texts += [r["text"] for r in oos]
        labels += ["out_of_scope"] * len(oos)
    return texts, labels


def batches(n, size, rng):
    idx = list(range(n))
    rng.shuffle(idx)
    return [idx[i:i + size] for i in range(0, n, size)]


def mean_loss(model, texts, y, loss_fn):
    model.eval()
    with torch.no_grad():
        ids, off = encode(texts, model.vocab)
        return loss_fn(model(ids, off), y).item()


def train(cfg=NEURAL):
    random.seed(SEED)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    tr_texts, tr_labels = labelled(read(SPLITS / "train.csv"), cfg)
    val = read(SPLITS / "val.csv")
    counts = Counter(w for t in tr_texts for w in tokens(t))
    vocab = {UNK: 0}
    for w, c in sorted(counts.items()):
        if c >= cfg["min_freq"]:
            vocab[w] = len(vocab)
    classes = sorted(set(tr_labels))
    cidx = {c: i for i, c in enumerate(classes)}
    y_tr = torch.tensor([cidx[l] for l in tr_labels])
    y_val = torch.tensor([cidx[r["intent"]] for r in val])
    val_texts = [r["text"] for r in val]

    model = MeanEmbed(len(vocab), cfg["embed_dim"], len(classes))
    model.vocab = vocab
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.CrossEntropyLoss()

    log, best, best_state, since = [], float("inf"), None, 0
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        for b in batches(len(tr_texts), cfg["batch_size"], rng):
            ids, off = encode([tr_texts[i] for i in b], vocab)
            opt.zero_grad()
            loss = loss_fn(model(ids, off), y_tr[b])
            loss.backward()
            opt.step()
        tr_loss = mean_loss(model, tr_texts, y_tr, loss_fn)
        va_loss = mean_loss(model, val_texts, y_val, loss_fn)
        log.append((epoch, tr_loss, va_loss))
        print(f"epoch {epoch:2d}  train loss {tr_loss:.4f}  validation loss {va_loss:.4f}")
        if va_loss < best - 1e-4:
            best, since = va_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        else:
            since += 1
            if since >= cfg["patience"]:
                print(f"Stopped after epoch {epoch}: no improvement for {cfg['patience']} epochs")
                break

    RESULTS.mkdir(exist_ok=True)
    with open(LOSS_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["epoch", "train_loss", "val_loss", "best"])
        for e, a, b in log:
            w.writerow([e, f"{a:.5f}", f"{b:.5f}", int(e == best_epoch)])
    MODELS.mkdir(exist_ok=True)
    torch.save(best_state, MODEL_PATH)
    imap = {r["intent"]: r["queue"] for r in read(CLIENT / "intent_to_queue.csv")}
    imap["out_of_scope"] = OOS
    VOCAB_PATH.write_text(json.dumps({"vocab": vocab, "classes": classes, "intent_to_queue": imap,
                                      "config": cfg, "best_epoch": best_epoch, "best_val_loss": best},
                                     indent=0), encoding="utf-8")
    print(f"Best epoch {best_epoch}, validation loss {best:.4f}; saved {MODEL_PATH} and {VOCAB_PATH}")


def load():
    meta = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    model = MeanEmbed(len(meta["vocab"]), meta["config"]["embed_dim"], len(meta["classes"]))
    model.load_state_dict(torch.load(MODEL_PATH, weights_only=True))
    model.eval()
    model.vocab = meta["vocab"]
    return model, meta


def queue_probs(model, meta, texts):
    ids, off = encode(texts, model.vocab)
    with torch.no_grad():
        p = torch.softmax(model(ids, off), dim=1).tolist()
    out = []
    for row in p:
        q = {k: 0.0 for k in QUEUES + [OOS]}
        for c, v in zip(meta["classes"], row):
            q[meta["intent_to_queue"][c]] += v
        out.append(q)
    return out


def known_words(model, text):
    return sum(w in model.vocab for w in tokens(text))


def write(src, dst, mode, op=None):
    model, meta = load()
    rows = read(src)
    probs = queue_probs(model, meta, [r["text"] for r in rows])
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        if mode == "probs":
            w.writerow(["id", "known_words"] + QUEUES + [OOS])
            for r, p in zip(rows, probs):
                w.writerow([r["id"], known_words(model, r["text"])] + [f"{p[q]:.6f}" for q in QUEUES + [OOS]])
        else:
            w.writerow(["id", "queue", "confidence"])
            for r, p in zip(rows, probs):
                q, c = decide(p, op, known_words(model, r["text"]) > 0)
                w.writerow([r["id"], q, f"{c:.4f}"])
    print(f"Wrote {mode} for {len(rows)} messages to {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "probs", "predict"])
    ap.add_argument("src", nargs="?")
    ap.add_argument("dst", nargs="?")
    ap.add_argument("--op", default="neural_v1")
    a = ap.parse_args()
    if a.cmd == "train":
        train()
    else:
        write(a.src, a.dst, a.cmd, load_op(a.op) if a.cmd == "predict" else None)


if __name__ == "__main__":
    main()
