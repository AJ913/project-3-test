"""The team's neural architectures, re-implemented once with one shared training loop.

  meanemb_a           Repo A src/neural.py: nn.EmbeddingBag(mean) + linear
  meanemb_own_a       Repo A src/neural_own.py: hand-written mean embedding + linear
  emb_keepstop_b      Repo B src/neural.py: EmbeddingBag(mean) + dropout + linear, negation-aware
                      tokenizer, stopwords kept
  emb_dropstop_b      the same with scikit-learn's stopword list removed
  embbag_linear_c     Repo C TriageEmbeddingBag, linear head (unigrams + bigrams)
  embbag_mlp_c        Repo C TriageEmbeddingBag, mean + max pooling + MLP head
  bilstm_c            Repo C TriageBiLSTM: packed 1-layer BiLSTM, mean + max pooling + MLP head

Each spec keeps its original tokenizer, vocabulary rule, sizes, optimizer, learning
rate, batch size, regularisation and stopping rule. All are trained on 77 intents only.
Stopping rule for all: keep the epoch with the lowest validation cross-entropy; stop
after `patience` epochs without an improvement of at least 1e-4, or at `max_epochs`.
"""
from __future__ import annotations

import json
import random
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..data import norm
from .classical import clean_text_preserve_negation

# ---------------------------------------------------------------- tokenizers

_B_TOK = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_C_TOK = re.compile(r"(?u)\b\w[\w']*\b")
_NEG_SHORT = ("cant", "dont", "wont", "didnt", "isnt", "doesnt")


def tokens_a(text: str) -> list[str]:
    return norm(text).split()


def tokens_b(text: str, keep_stop: bool = True) -> list[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    out = []
    for w in _B_TOK.findall(str(text).lower()):
        out += [w, "not"] if (w.endswith("n't") or w in _NEG_SHORT) else [w]
    return out if keep_stop else [w for w in out if w not in ENGLISH_STOP_WORDS]


def tokens_c(text: str, bigrams: bool, max_tokens: int = 128) -> list[str]:
    unis = _C_TOK.findall(clean_text_preserve_negation(text))[:max_tokens]
    if not bigrams or len(unis) <= 1:
        return unis
    return unis + [f"{a}_{b}" for a, b in zip(unis, unis[1:])]


def tokenize(scheme: str, text: str) -> list[str]:
    return {
        "a": lambda t: tokens_a(t),
        "b_keep": lambda t: tokens_b(t, True),
        "b_drop": lambda t: tokens_b(t, False),
        "c_bag": lambda t: tokens_c(t, True),
        "c_seq": lambda t: tokens_c(t, False, 80),
    }[scheme](text)


# ---------------------------------------------------------------- vocabularies

def build_vocab(scheme: str, texts: list[str]) -> dict[str, int]:
    """Training-only vocabulary, following each repo's rule."""
    if scheme == "a":                                     # every training word, <unk> = 0
        counts = Counter(w for t in texts for w in tokens_a(t))
        vocab = {"<unk>": 0}
        for w in sorted(counts):
            vocab[w] = len(vocab)
        return vocab
    if scheme.startswith("b"):                            # min count 2, <pad> = 0, <unk> = 1
        counts = Counter(w for t in texts for w in tokenize(scheme, t))
        vocab = {"<pad>": 0, "<unk>": 1}
        for w, n in counts.items():
            if n >= 2:
                vocab[w] = len(vocab)
        return vocab
    # Repo C: unigrams seen twice; for bags also the 8,000 most common bigrams seen 3 times
    uni = Counter(w for t in texts for w in tokens_c(t, False))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for w in sorted(uni):
        if uni[w] >= 2:
            vocab[w] = len(vocab)
    if scheme == "c_bag":
        bi = Counter()
        for t in texts:
            u = tokens_c(t, False)
            bi.update(f"{a}_{b}" for a, b in zip(u, u[1:]))
        for w in sorted(w for w, n in bi.most_common(8000) if n >= 3 and w not in vocab):
            vocab[w] = len(vocab)
    return vocab


def encode(scheme: str, vocab: dict[str, int], text: str) -> list[int]:
    toks = tokenize(scheme, text)
    if scheme == "a":
        return [vocab.get(w, 0) for w in toks] or [0]
    if scheme.startswith("b"):
        return [vocab.get(w, 1) for w in toks] or [1]
    ids = [vocab.get(w, 1) for w in toks]
    if scheme == "c_bag":                                 # Repo C drops unknown tokens from bags
        ids = [i for i in ids if i != 1]
    return ids or [1]


# ---------------------------------------------------------------- architectures

class MeanEmbed(nn.Module):
    def __init__(self, vocab_size, n_classes, embed_dim=64, **_):
        super().__init__()
        self.embed = nn.EmbeddingBag(vocab_size, embed_dim, mode="mean")
        self.out = nn.Linear(embed_dim, n_classes)

    def forward(self, ids, offsets):
        return self.out(self.embed(ids, offsets))


class OwnMeanEmbedding(nn.Module):
    """Repo A's hand-written equivalent of nn.EmbeddingBag(mode='mean')."""

    def __init__(self, vocab_size, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(vocab_size, dim))

    def forward(self, ids, offsets):
        vectors = self.weight[ids]
        lengths = torch.diff(offsets, append=torch.tensor([len(ids)]))
        message = torch.repeat_interleave(torch.arange(len(offsets)), lengths)
        sums = torch.zeros(len(offsets), self.weight.shape[1]).index_add(0, message, vectors)
        return sums / lengths.unsqueeze(1).float()


class OwnMeanEmbed(nn.Module):
    def __init__(self, vocab_size, n_classes, embed_dim=64, **_):
        super().__init__()
        self.embed = OwnMeanEmbedding(vocab_size, embed_dim)
        self.out = nn.Linear(embed_dim, n_classes)

    def forward(self, ids, offsets):
        return self.out(self.embed(ids, offsets))


class BagClassifier(nn.Module):
    def __init__(self, vocab_size, n_classes, embed_dim=128, dropout=0.3, **_):
        super().__init__()
        self.emb = nn.EmbeddingBag(vocab_size, embed_dim, mode="mean", padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(embed_dim, n_classes)

    def forward(self, ids, offsets):
        return self.out(self.drop(self.emb(ids, offsets)))


class TriageEmbeddingBag(nn.Module):
    def __init__(self, vocab_size, n_classes, embed_dim=128, hidden_dim=128, dropout=0.3,
                 use_max_pool=True, use_mlp=True, **_):
        super().__init__()
        self.emb_mean = nn.EmbeddingBag(vocab_size, embed_dim, mode="mean")
        self.emb_max = nn.EmbeddingBag(vocab_size, embed_dim, mode="max") if use_max_pool else None
        d = embed_dim * 2 if use_max_pool else embed_dim
        if use_mlp:
            self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, hidden_dim), nn.GELU(),
                                      nn.Dropout(dropout), nn.Linear(hidden_dim, n_classes))
        else:
            self.head = nn.Sequential(nn.Dropout(dropout * 0.5), nn.Linear(d, n_classes))

    def forward(self, ids, offsets):
        h = self.emb_mean(ids, offsets)
        if self.emb_max is not None:
            h = torch.cat([h, self.emb_max(ids, offsets)], dim=-1)
        return self.head(h)


class TriageBiLSTM(nn.Module):
    def __init__(self, vocab_size, n_classes, embed_dim=128, hidden_dim=128, dropout=0.3, **_):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.emb_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=1, batch_first=True, bidirectional=True)
        d = hidden_dim * 4
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, hidden_dim), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden_dim, n_classes))

    def forward(self, padded, lengths):
        emb = self.emb_drop(self.embedding(padded))
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=padded.size(1))
        mask = (torch.arange(padded.size(1)).unsqueeze(0) < lengths.unsqueeze(1)).unsqueeze(-1)
        h_mean = (out * mask).sum(1) / lengths.unsqueeze(1).clamp(min=1).float()
        h_max = torch.where(mask, out, torch.tensor(-1e9)).max(1).values
        return self.head(torch.cat([h_mean, h_max], dim=-1))


ARCHS = {"MeanEmbed": MeanEmbed, "OwnMeanEmbed": OwnMeanEmbed, "BagClassifier": BagClassifier,
         "TriageEmbeddingBag": TriageEmbeddingBag, "TriageBiLSTM": TriageBiLSTM}


# ---------------------------------------------------------------- specs

@dataclass
class NeuralSpec:
    name: str
    arch: str
    scheme: str
    arch_kwargs: dict
    optimizer: str = "adam"
    lr: float = 0.005
    weight_decay: float = 0.0
    batch_size: int = 64
    max_epochs: int = 60
    patience: int = 5
    label_smoothing: float = 0.0
    class_weights: bool = False
    grad_clip: float | None = None
    source: str = ""


SPECS = {
    "meanemb_a": NeuralSpec("meanemb_a", "MeanEmbed", "a", {"embed_dim": 64}, source="Repo A src/neural.py"),
    "meanemb_own_a": NeuralSpec("meanemb_own_a", "OwnMeanEmbed", "a", {"embed_dim": 64},
                                source="Repo A src/neural_own.py"),
    "emb_keepstop_b": NeuralSpec("emb_keepstop_b", "BagClassifier", "b_keep", {"embed_dim": 128, "dropout": 0.3},
                                 lr=3e-3, weight_decay=1e-6, source="Repo B src/neural.py (emb_keepstop)"),
    "emb_dropstop_b": NeuralSpec("emb_dropstop_b", "BagClassifier", "b_drop", {"embed_dim": 128, "dropout": 0.3},
                                 lr=3e-3, weight_decay=1e-6, source="Repo B src/neural.py (emb_dropstop)"),
    "embbag_linear_c": NeuralSpec("embbag_linear_c", "TriageEmbeddingBag", "c_bag",
                                  {"embed_dim": 128, "dropout": 0.2, "use_max_pool": False, "use_mlp": False},
                                  "adamw", 5e-3, 1e-2, 64, 50, 5, 0.05, True, 2.0,
                                  "Repo C src/neural.py (embeddingbag_linear_head)"),
    "embbag_mlp_c": NeuralSpec("embbag_mlp_c", "TriageEmbeddingBag", "c_bag",
                               {"embed_dim": 128, "hidden_dim": 128, "dropout": 0.3, "use_max_pool": True,
                                "use_mlp": True},
                               "adamw", 3e-3, 1e-2, 64, 50, 5, 0.05, True, 2.0,
                               "Repo C src/neural.py (embeddingbag_mlp_core)"),
    "bilstm_c": NeuralSpec("bilstm_c", "TriageBiLSTM", "c_seq", {"embed_dim": 128, "hidden_dim": 128, "dropout": 0.3},
                           "adamw", 3e-3, 1e-2, 64, 50, 5, 0.05, True, 2.0, "Repo C src/neural.py (packed_bilstm)"),
}


def _batch(seq_mode: bool, encoded: list[list[int]]):
    if seq_mode:
        lengths = torch.tensor([len(e) for e in encoded])
        padded = torch.zeros(len(encoded), int(lengths.max()), dtype=torch.long)
        for i, e in enumerate(encoded):
            padded[i, :len(e)] = torch.tensor(e)
        return padded, lengths
    offsets = torch.tensor([0] + [len(e) for e in encoded[:-1]]).cumsum(0)
    return torch.tensor([t for e in encoded for t in e]), offsets


def class_weights(y: np.ndarray, n: int) -> torch.Tensor:
    """Repo C compute_class_weights (inverse frequency to the power 0.75, mean 1)."""
    counts = np.maximum(np.bincount(y, minlength=n).astype(float), 1.0)
    inv = (len(y) / (n * counts)) ** 0.75
    return torch.tensor(inv / inv.mean(), dtype=torch.float32)


class NeuralModel:
    kind = "neural"

    def __init__(self, spec: NeuralSpec, n_classes: int = 77, seed: int = 42):
        self.spec, self.n_classes, self.seed = spec, n_classes, seed
        self.vocab: dict[str, int] = {}
        self.net: nn.Module | None = None
        self.history: list[dict] = []
        self.info: dict = {}

    @property
    def seq_mode(self) -> bool:
        return self.spec.arch == "TriageBiLSTM"

    def _encode(self, texts):
        return [encode(self.spec.scheme, self.vocab, t) for t in texts]

    def _logits(self, encoded, bs=512):
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(encoded), bs):
                out.append(self.net(*_batch(self.seq_mode, encoded[i:i + bs])))
        return torch.cat(out)

    def fit(self, texts, y, val_texts, val_y):
        s = self.spec
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        y, val_y = np.asarray(y), np.asarray(val_y)
        self.vocab = build_vocab(s.scheme, list(texts))
        X, Xv = self._encode(texts), self._encode(val_texts)
        self.net = ARCHS[s.arch](len(self.vocab), self.n_classes, **s.arch_kwargs)
        opt_cls = torch.optim.AdamW if s.optimizer == "adamw" else torch.optim.Adam
        opt = opt_cls(self.net.parameters(), lr=s.lr, weight_decay=s.weight_decay)
        w = class_weights(y, self.n_classes) if s.class_weights else None
        loss_tr = nn.CrossEntropyLoss(weight=w, label_smoothing=s.label_smoothing)
        loss_va = nn.CrossEntropyLoss()
        yt, yv = torch.tensor(y), torch.tensor(val_y)
        gen = torch.Generator().manual_seed(self.seed)
        best, best_state, since = float("inf"), None, 0
        for epoch in range(1, s.max_epochs + 1):
            self.net.train()
            total = 0.0
            for b in torch.randperm(len(X), generator=gen).split(s.batch_size):
                b = b.tolist()
                opt.zero_grad()
                loss = loss_tr(self.net(*_batch(self.seq_mode, [X[i] for i in b])), yt[b])
                loss.backward()
                if s.grad_clip:
                    nn.utils.clip_grad_norm_(self.net.parameters(), s.grad_clip)
                opt.step()
                total += loss.item() * len(b)
            vl_logits = self._logits(Xv)
            vl = loss_va(vl_logits, yv).item()
            va_acc = float((vl_logits.argmax(1) == yv).float().mean())
            self.history.append({"epoch": epoch, "train_loss": total / len(X), "val_loss": vl, "val_accuracy": va_acc})
            if vl < best - 1e-4:
                best, since = vl, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                self.info["best_epoch"] = epoch
            else:
                since += 1
                if since >= s.patience:
                    break
        self.net.load_state_dict(best_state)
        self.info.update(epochs_ran=len(self.history), best_val_loss=best, vocab_size=len(self.vocab))
        return self

    def predict_proba(self, texts) -> np.ndarray:
        return torch.softmax(self._logits(self._encode(list(texts))), 1).numpy()

    def known_tokens(self, text: str) -> int:
        unk = {"<unk>", "<UNK>", "<pad>", "<PAD>"}
        return sum(1 for w in tokenize(self.spec.scheme, text) if w in self.vocab and w not in unk)

    def hyperparameters(self) -> dict:
        d = asdict(self.spec)
        d.pop("name"), d.pop("source")
        d.update(seed=self.seed, vocab_size=len(self.vocab))
        return d

    # ---------------------------------------------------------- persistence
    def save(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), directory / "weights.pt")
        (directory / "vocab.json").write_text(json.dumps(self.vocab), encoding="utf-8")
        return {"spec": asdict(self.spec), "seed": self.seed, "n_classes": self.n_classes, "info": self.info}

    @classmethod
    def load(cls, directory: Path, meta: dict) -> "NeuralModel":
        m = cls(NeuralSpec(**meta["spec"]), meta["n_classes"], meta["seed"])
        m.vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
        m.net = ARCHS[m.spec.arch](len(m.vocab), m.n_classes, **m.spec.arch_kwargs)
        m.net.load_state_dict(torch.load(directory / "weights.pt", weights_only=True))
        m.net.eval()
        m.info = meta.get("info", {})
        return m


def timed_fit(model, *args):
    t = time.perf_counter()
    model.fit(*args)
    return time.perf_counter() - t
