"""Custom from-scratch embedding classifier: EmbeddingBag(mean) + linear 77."""
import numpy as np, torch, torch.nn as nn
from collections import Counter

class BagClassifier(nn.Module):
    def __init__(self, V, d, C, p=0.3):
        super().__init__()
        self.emb = nn.EmbeddingBag(V, d, mode="mean", padding_idx=0)
        self.drop = nn.Dropout(p); self.out = nn.Linear(d, C)
    def forward(self, ids, offsets):
        return self.out(self.drop(self.emb(ids, offsets)))

class Vocab:
    def __init__(self, docs, min_count=2):
        c = Counter(t for d in docs for t in d)
        self.itos = ["<pad>", "<unk>"] + [t for t, n in c.items() if n >= min_count]
        self.stoi = {t: i for i, t in enumerate(self.itos)}
    def enc(self, d):
        return [self.stoi.get(t, 1) for t in d] or [1]

def batchify(encs, idx):
    seqs = [encs[i] for i in idx]
    offs = torch.tensor([0] + [len(s) for s in seqs[:-1]]).cumsum(0)
    return torch.tensor([t for s in seqs for t in s]), offs

def predict_proba(model, encs):
    model.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(encs), 512):
            ids, offs = batchify(encs, range(s, min(s + 512, len(encs))))
            out.append(torch.softmax(model(ids, offs), 1).numpy())
    return np.vstack(out)

def fit(tr_docs, ytr, va_docs, yva, C, seed, d=128, lr=3e-3, bs=64, max_ep=60,
        patience=5, log=None):
    torch.manual_seed(seed); np.random.seed(seed)
    vocab = Vocab(tr_docs)
    Xtr = [vocab.enc(x) for x in tr_docs]; Xva = [vocab.enc(x) for x in va_docs]
    model = BagClassifier(len(vocab.itos), d, C)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-6)
    lossf = nn.CrossEntropyLoss(); ytr_t = torch.tensor(ytr); yva_t = torch.tensor(yva)
    best, best_state, bad, rows = 1e9, None, 0, []
    for ep in range(1, max_ep + 1):
        model.train(); perm = np.random.permutation(len(Xtr)); tot = 0
        for s in range(0, len(perm), bs):
            b = perm[s:s + bs]; ids, offs = batchify(Xtr, b)
            loss = lossf(model(ids, offs), ytr_t[b])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            ids, offs = batchify(Xva, range(len(Xva)))
            vl = lossf(model(ids, offs), yva_t).item()
        rows.append((ep, tot / len(perm), vl))
        if vl < best - 1e-4:
            best, bad = vl, 0; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state)
    if log is not None: log.extend(rows)
    return model, vocab, rows
