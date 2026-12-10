"""Role 3: PyTorch Neural Text Classifiers (TriageEmbeddingBag + Stretch TriageBiLSTM).

Aligned with unmodified client/accept.py (`id,queue,confidence` CSVs, `OUT_OF_SCOPE` gold)
and official PM checks (`results/val/neural_loss.csv`, `results/val/neural_loss.png`,
`results/val/neural.json`).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.calibration import (
    OOS_LABEL,
    extract_signals,
    fit_temperature,
    is_oos_label,
    load_intent_to_queue,
    optimize_operating_point,
    plot_tradeoff_chart,
    route_batch,
    save_operating_point,
)
from src.text_utils import clean_text_preserve_negation

ROOT = Path(__file__).resolve().parents[1]
CLIENT_DIR = ROOT / "client"
DATA_DIR = ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"
MODELS_DIR = ROOT / "models"
RESULTS_VAL_DIR = ROOT / "results" / "val"

SEED = 42
TOKEN_RE = re.compile(r"(?u)\b\w[\w']*\b")
PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_IDX = 0
UNK_IDX = 1


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize_unigrams(text: str, max_tokens: int = 128) -> List[str]:
    return TOKEN_RE.findall(clean_text_preserve_negation(text))[:max_tokens]


def tokenize_with_bigrams(text: str, max_unigrams: int = 128) -> List[str]:
    unis = tokenize_unigrams(text, max_tokens=max_unigrams)
    if len(unis) <= 1:
        return unis
    bigrams = [f"{unis[i]}_{unis[i+1]}" for i in range(len(unis) - 1)]
    return unis + bigrams


def build_vocab(
    train_texts: Sequence[str],
    min_freq_uni: int = 2,
    min_freq_bi: int = 3,
    max_bigrams: int = 8000,
) -> Dict[str, Any]:
    """Fit unigram + top-bigram vocabulary strictly on Train."""
    uni_counts: Counter[str] = Counter()
    bi_counts: Counter[str] = Counter()
    for t in train_texts:
        unis = tokenize_unigrams(t)
        uni_counts.update(unis)
        if len(unis) > 1:
            bi_counts.update(f"{unis[i]}_{unis[i+1]}" for i in range(len(unis) - 1))

    token_to_id: Dict[str, int] = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
    unigram_vocab: List[str] = []

    for tok, cnt in sorted(uni_counts.items()):
        if cnt >= min_freq_uni:
            token_to_id[tok] = len(token_to_id)
            unigram_vocab.append(tok)

    bi_kept = [
        tok
        for tok, cnt in bi_counts.most_common(max_bigrams)
        if cnt >= min_freq_bi and tok not in token_to_id
    ]
    for tok in sorted(bi_kept):
        token_to_id[tok] = len(token_to_id)

    uni_token_to_id: Dict[str, int] = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
    for tok in unigram_vocab:
        uni_token_to_id[tok] = len(uni_token_to_id)

    return {
        "token_to_id": token_to_id,
        "uni_token_to_id": uni_token_to_id,
        "unigram_vocab": unigram_vocab,
        "n_unigrams": len(unigram_vocab),
        "n_bigrams": len(bi_kept),
        "vocab_size": len(token_to_id),
        "uni_vocab_size": len(uni_token_to_id),
    }


def encode_bag(text: str, token_to_id: Dict[str, int], use_bigrams: bool = True) -> List[int]:
    toks = tokenize_with_bigrams(text) if use_bigrams else tokenize_unigrams(text)
    if not toks:
        return [UNK_IDX]
    ids = [token_to_id.get(tok, UNK_IDX) for tok in toks]
    known = [i for i in ids if i != UNK_IDX]
    return known if known else [UNK_IDX]


def encode_seq(text: str, uni_token_to_id: Dict[str, int], max_len: int = 80) -> List[int]:
    toks = tokenize_unigrams(text, max_tokens=max_len)
    if not toks:
        return [UNK_IDX]
    return [uni_token_to_id.get(tok, UNK_IDX) for tok in toks]


def compute_neural_oov_ratios(texts: Sequence[str], unigram_set: set[str]) -> np.ndarray:
    ratios = np.zeros(len(texts), dtype=np.float64)
    for i, t in enumerate(texts):
        unis = tokenize_unigrams(t)
        ratios[i] = 1.0 if not unis else sum(1 for u in unis if u not in unigram_set) / len(unis)
    return ratios


class BagDataset(Dataset):
    def __init__(self, encoded: List[List[int]], labels: np.ndarray) -> None:
        self.encoded = encoded
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> Tuple[List[int], int]:
        return self.encoded[idx], int(self.labels[idx])


def collate_bag(batch: List[Tuple[List[int], int]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens: List[int] = []
    offsets: List[int] = []
    labels: List[int] = []
    cur = 0
    for ids, y in batch:
        offsets.append(cur)
        tokens.extend(ids)
        cur += len(ids)
        labels.append(y)
    return (
        torch.tensor(tokens, dtype=torch.long),
        torch.tensor(offsets, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


class SeqDataset(Dataset):
    def __init__(self, encoded: List[List[int]], labels: np.ndarray) -> None:
        self.encoded = encoded
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> Tuple[List[int], int]:
        return self.encoded[idx], int(self.labels[idx])


def collate_seq(batch: List[Tuple[List[int], int]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([len(ids) for ids, _ in batch], dtype=torch.long)
    max_len = int(lengths.max().item())
    padded = torch.full((len(batch), max_len), PAD_IDX, dtype=torch.long)
    labels = torch.tensor([y for _, y in batch], dtype=torch.long)
    for i, (ids, _) in enumerate(batch):
        padded[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return padded, lengths, labels


class TriageEmbeddingBag(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.3,
        use_max_pool: bool = True,
        use_mlp: bool = True,
    ) -> None:
        super().__init__()
        self.use_max_pool = use_max_pool
        self.use_mlp = use_mlp
        self.emb_mean = nn.EmbeddingBag(vocab_size, embed_dim, mode="mean", sparse=False)
        self.emb_max = nn.EmbeddingBag(vocab_size, embed_dim, mode="max", sparse=False) if use_max_pool else None
        in_dim = embed_dim * 2 if use_max_pool else embed_dim

        if use_mlp:
            self.head = nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Dropout(dropout),
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            )
        else:
            self.head = nn.Sequential(nn.Dropout(dropout * 0.5), nn.Linear(in_dim, num_classes))

    def forward(self, tokens: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        h_mean = self.emb_mean(tokens, offsets)
        h = torch.cat([h_mean, self.emb_max(tokens, offsets)], dim=-1) if self.emb_max is not None else h_mean
        return self.head(h)


class TriageBiLSTM(nn.Module):
    """Stretch Packed BiLSTM with masked mean + max pooling (avoids Brief Page 11 padding trap)."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.emb_drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        out_dim = hidden_dim * 2 * 2
        self.head = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
            nn.Linear(out_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, padded_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        emb = self.emb_drop(self.embedding(padded_ids))
        packed = nn.utils.rnn.pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=padded_ids.size(1))

        max_len = out.size(1)
        arange = torch.arange(max_len, device=padded_ids.device).unsqueeze(0)
        mask = (arange < lengths.unsqueeze(1)).unsqueeze(-1)

        h_mean = (out * mask.float()).sum(dim=1) / lengths.unsqueeze(1).clamp(min=1).float().to(out.device)
        neg_inf = torch.tensor(-1e9, device=out.device, dtype=out.dtype)
        h_max = torch.where(mask, out, neg_inf).max(dim=1).values
        return self.head(torch.cat([h_mean, h_max], dim=-1))


def compute_class_weights(y_train: np.ndarray, num_classes: int, oos_idx: Optional[int] = None) -> torch.Tensor:
    counts = np.maximum(np.bincount(y_train, minlength=num_classes).astype(np.float64), 1.0)
    inv = (len(y_train) / (num_classes * counts)) ** 0.75
    if oos_idx is not None:
        inv[oos_idx] *= 1.5
    inv = inv / np.mean(inv)
    return torch.tensor(inv, dtype=torch.float32)


def train_loop(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    val_y_int: np.ndarray,
    val_queues: Sequence[str],
    classes: Sequence[str],
    intent_to_queue: Dict[str, str],
    class_weights: torch.Tensor,
    *,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    label_smoothing: float = 0.05,
    patience: int = 5,
    min_delta: float = 1e-4,
    max_epochs: int = 50,
    device: torch.device,
) -> Dict[str, Any]:
    model.to(device)
    criterion_train = nn.CrossEntropyLoss(weight=class_weights.to(device), label_smoothing=label_smoothing)
    criterion_val = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    no_improve = 0
    history: List[Dict[str, Any]] = []

    cls_to_queue = [OOS_LABEL if is_oos_label(str(c)) else intent_to_queue[str(c)] for c in classes]
    in_scope_mask = np.array([q != OOS_LABEL for q in val_queues], dtype=bool)
    val_queues_arr = np.asarray(val_queues)

    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for b1, b2, by in train_loader:
            b1, b2, by = b1.to(device), b2.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(b1, b2)
            loss = criterion_train(logits, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(by)
            tr_n += len(by)
        train_loss = tr_loss_sum / max(tr_n, 1)

        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        all_logits: List[np.ndarray] = []
        with torch.no_grad():
            for b1, b2, by in val_loader:
                b1, b2, by = b1.to(device), b2.to(device), by.to(device)
                logits = model(b1, b2)
                loss = criterion_val(logits, by)
                val_loss_sum += float(loss.item()) * len(by)
                val_n += len(by)
                all_logits.append(logits.cpu().numpy())

        val_loss = val_loss_sum / max(val_n, 1)
        logits_np = np.concatenate(all_logits, axis=0)
        pred_cls = np.argmax(logits_np, axis=1)
        val_intent_acc = float(np.mean(pred_cls[in_scope_mask] == val_y_int[in_scope_mask]))
        pred_queues = np.array([cls_to_queue[i] for i in pred_cls])
        val_queue_acc = float(np.mean(pred_queues[in_scope_mask] == val_queues_arr[in_scope_mask]))

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "val_intent_acc": round(val_intent_acc, 5),
                "val_queue_acc": round(val_queue_acc, 5),
            }
        )

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    best_logits_list: List[np.ndarray] = []
    with torch.no_grad():
        for b1, b2, _by in val_loader:
            b1, b2 = b1.to(device), b2.to(device)
            best_logits_list.append(model(b1, b2).cpu().numpy())
    best_val_logits = np.concatenate(best_logits_list, axis=0)

    return {
        "best_state": best_state,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "epochs_ran": len(history),
        "history": history,
        "val_logits": best_val_logits,
    }


def plot_loss_curve(history_df: pd.DataFrame, best_epoch: int, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)
    fig.suptitle(
        f"PyTorch TriageEmbeddingBag — Training Discipline & Early Stopping (Checkpoint @ Epoch {best_epoch})",
        fontsize=12.5,
        fontweight="bold",
    )

    ax = axes[0]
    ax.plot(history_df["epoch"], history_df["train_loss"], label="Train Loss (CE + Label Smoothing 0.05)", linewidth=2.2, color="#1f77b4")
    ax.plot(history_df["epoch"], history_df["val_loss"], label="Validation Loss (Unweighted CE)", linewidth=2.2, linestyle="--", color="#d62728")
    ax.axvline(best_epoch, color="#2e7d32", linestyle=":", linewidth=2.0, label=f"Best Checkpoint (Epoch {best_epoch})")
    best_row = history_df[history_df["epoch"] == best_epoch].iloc[0]
    ax.scatter([best_epoch], [best_row["val_loss"]], color="#2e7d32", s=80, zorder=5)
    ax.annotate(
        f"min val_loss = {best_row['val_loss']:.4f}\n(patience=5 stop @ ep {int(history_df['epoch'].max())})",
        xy=(best_epoch, best_row["val_loss"]),
        xytext=(10, 18),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        color="#1b5e20",
    )
    ax.set_title("Cross-Entropy Loss Curve")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)

    ax2 = axes[1]
    ax2.plot(history_df["epoch"], history_df["val_intent_acc"] * 100.0, label="Val 77-Intent Accuracy (%)", linewidth=2.2, color="#9467bd")
    ax2.plot(history_df["epoch"], history_df["val_queue_acc"] * 100.0, label="Val 7-Queue Accuracy (%)", linewidth=2.2, color="#ff7f0e")
    ax2.axvline(best_epoch, color="#2e7d32", linestyle=":", linewidth=2.0, label=f"Best Checkpoint (Epoch {best_epoch})")
    ax2.set_title("Validation Accuracy Progression")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(50, 100)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5, loc="lower right")

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Saved neural loss curve to {out_path}")


def calibrate_and_summarize(
    val_logits: np.ndarray,
    val_y_int: np.ndarray,
    val_queues: Sequence[str],
    val_texts: Sequence[str],
    oov_ratios: np.ndarray,
    classes: Sequence[str],
    intent_to_queue: Dict[str, str],
) -> Dict[str, Any]:
    best_t, cal_stats = fit_temperature(val_logits, val_y_int)
    signals = extract_signals(val_logits, classes, best_t, intent_to_queue)
    op, val_summary = optimize_operating_point(
        signals["queue_probs"],
        signals["p_oos"],
        signals["h_norm"],
        val_queues,
        temperature=best_t,
        texts=val_texts,
        oov_ratios=oov_ratios,
        enforce_bayes_cost=True,
        enable_lexical_fraud_veto=True,
    )
    preds, confs, reasons = route_batch(
        signals["queue_probs"],
        signals["p_oos"],
        signals["h_norm"],
        op,
        texts=val_texts,
        oov_ratios=oov_ratios,
    )
    return {
        "calibration": cal_stats,
        "signals": signals,
        "operating_point": op,
        "val_summary": val_summary,
        "preds": preds,
        "confs": confs,
        "reasons": reasons,
    }


def run_neural_suite() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Training PyTorch models on device={device} (seed={SEED})", flush=True)

    train_df = pd.read_csv(SPLITS_DIR / "train.csv")
    oos_train_raw = pd.read_csv(DATA_DIR / "oos_train.csv")
    oos_train_df = pd.DataFrame(
        {
            "id": [f"OOSTR{i:03d}" for i in range(1, len(oos_train_raw) + 1)],
            "text": oos_train_raw["text"].astype(str),
            "queue": oos_train_raw["queue"].astype(str),
            "intent": "out_of_scope",
            "source": "clinc150_oos_train",
        }
    )
    val_df = pd.read_csv(SPLITS_DIR / "val.csv")
    intent_to_queue = load_intent_to_queue()

    train_all = pd.concat([train_df, oos_train_df], ignore_index=True)
    train_texts = train_all["text"].astype(str).tolist()
    val_texts = val_df["text"].astype(str).tolist()
    val_queues = val_df["queue"].astype(str).tolist()
    val_ids = val_df["id"].astype(str).tolist()

    classes = sorted(train_df["intent"].astype(str).unique().tolist()) + ["out_of_scope"]
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    oos_idx = cls_to_idx["out_of_scope"]

    y_train = np.array([cls_to_idx[c] for c in train_all["intent"].astype(str)], dtype=np.int64)
    y_val = np.array([cls_to_idx[c] for c in val_df["intent"].astype(str)], dtype=np.int64)

    vocab = build_vocab(train_texts, min_freq_uni=2, min_freq_bi=3, max_bigrams=8000)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_VAL_DIR.mkdir(parents=True, exist_ok=True)

    with (MODELS_DIR / "vocab.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(vocab, f, indent=2)
        f.write("\n")
    print(f"[OK] Built Train-only vocab: {vocab['n_unigrams']} unigrams + {vocab['n_bigrams']} bigrams = {vocab['vocab_size']} tokens", flush=True)

    token_to_id = vocab["token_to_id"]
    uni_token_to_id = vocab["uni_token_to_id"]
    unigram_set = set(vocab["unigram_vocab"])
    val_oov_ratios = compute_neural_oov_ratios(val_texts, unigram_set)
    class_weights = compute_class_weights(y_train, len(classes), oos_idx=oos_idx)

    tr_bag = [encode_bag(t, token_to_id, use_bigrams=True) for t in train_texts]
    va_bag = [encode_bag(t, token_to_id, use_bigrams=True) for t in val_texts]
    g = torch.Generator().manual_seed(SEED)
    train_bag_loader = DataLoader(BagDataset(tr_bag, y_train), batch_size=64, shuffle=True, collate_fn=collate_bag, generator=g)
    val_bag_loader = DataLoader(BagDataset(va_bag, y_val), batch_size=128, shuffle=False, collate_fn=collate_bag)

    neural_ablations: Dict[str, Any] = {}

    print("\n=== [Neural Ablation 1] EmbeddingBag (mean) + Single Linear Head (Brief Page 11) ===", flush=True)
    set_seed(SEED)
    lin_model = TriageEmbeddingBag(vocab_size=vocab["vocab_size"], num_classes=len(classes), embed_dim=128, dropout=0.2, use_max_pool=False, use_mlp=False)
    lin_train = train_loop(lin_model, train_bag_loader, val_bag_loader, y_val, val_queues, classes, intent_to_queue, class_weights, lr=5e-3, weight_decay=1e-2, label_smoothing=0.05, patience=5, min_delta=1e-4, max_epochs=50, device=device)
    lin_cal = calibrate_and_summarize(lin_train["val_logits"], y_val, val_queues, val_texts, val_oov_ratios, classes, intent_to_queue)
    best_lin = lin_train["history"][lin_train["best_epoch"] - 1]
    neural_ablations["embeddingbag_linear_head"] = {
        "best_epoch": lin_train["best_epoch"], "epochs_ran": lin_train["epochs_ran"], "best_val_loss": lin_train["best_val_loss"],
        "val_intent_acc": round(best_lin["val_intent_acc"] * 100.0, 2), "val_queue_acc": round(best_lin["val_queue_acc"] * 100.0, 2),
        "calibration": lin_cal["calibration"], **lin_cal["val_summary"],
    }
    print(f"  Linear Head: ep={lin_train['best_epoch']}/{lin_train['epochs_ran']}, val_loss={lin_train['best_val_loss']:.4f}, cost=Rs {lin_cal['val_summary']['cost_per_1000']:.1f}, fraud={lin_cal['val_summary']['f']}, oos={lin_cal['val_summary']['oos_auto']}", flush=True)

    print("\n=== [Neural Core] TriageEmbeddingBag (Mean+Max + LayerNorm + GELU MLP + Label Smoothing 0.05) ===", flush=True)
    set_seed(SEED)
    mlp_model = TriageEmbeddingBag(vocab_size=vocab["vocab_size"], num_classes=len(classes), embed_dim=128, hidden_dim=128, dropout=0.3, use_max_pool=True, use_mlp=True)
    mlp_train = train_loop(mlp_model, train_bag_loader, val_bag_loader, y_val, val_queues, classes, intent_to_queue, class_weights, lr=3e-3, weight_decay=1e-2, label_smoothing=0.05, patience=5, min_delta=1e-4, max_epochs=50, device=device)
    mlp_cal = calibrate_and_summarize(mlp_train["val_logits"], y_val, val_queues, val_texts, val_oov_ratios, classes, intent_to_queue)
    best_mlp = mlp_train["history"][mlp_train["best_epoch"] - 1]
    neural_ablations["embeddingbag_mlp_core"] = {
        "best_epoch": mlp_train["best_epoch"], "epochs_ran": mlp_train["epochs_ran"], "best_val_loss": mlp_train["best_val_loss"],
        "val_intent_acc": round(best_mlp["val_intent_acc"] * 100.0, 2), "val_queue_acc": round(best_mlp["val_queue_acc"] * 100.0, 2),
        "calibration": mlp_cal["calibration"], **mlp_cal["val_summary"],
    }
    print(f"  MLP Core:    ep={mlp_train['best_epoch']}/{mlp_train['epochs_ran']}, val_loss={mlp_train['best_val_loss']:.4f}, cost=Rs {mlp_cal['val_summary']['cost_per_1000']:.1f}, fraud={mlp_cal['val_summary']['f']}, oos={mlp_cal['val_summary']['oos_auto']}", flush=True)

    print("\n=== [Neural Stretch] TriageBiLSTM (Packed Sequences + Masked Mean+Max Pooling) ===", flush=True)
    tr_seq = [encode_seq(t, uni_token_to_id) for t in train_texts]
    va_seq = [encode_seq(t, uni_token_to_id) for t in val_texts]
    g_seq = torch.Generator().manual_seed(SEED)
    train_seq_loader = DataLoader(SeqDataset(tr_seq, y_train), batch_size=64, shuffle=True, collate_fn=collate_seq, generator=g_seq)
    val_seq_loader = DataLoader(SeqDataset(va_seq, y_val), batch_size=128, shuffle=False, collate_fn=collate_seq)

    set_seed(SEED)
    bilstm_model = TriageBiLSTM(vocab_size=vocab["uni_vocab_size"], num_classes=len(classes), embed_dim=128, hidden_dim=128, dropout=0.3)
    bilstm_train = train_loop(bilstm_model, train_seq_loader, val_seq_loader, y_val, val_queues, classes, intent_to_queue, class_weights, lr=3e-3, weight_decay=1e-2, label_smoothing=0.05, patience=5, min_delta=1e-4, max_epochs=50, device=device)
    bilstm_cal = calibrate_and_summarize(bilstm_train["val_logits"], y_val, val_queues, val_texts, val_oov_ratios, classes, intent_to_queue)
    best_bi = bilstm_train["history"][bilstm_train["best_epoch"] - 1]
    neural_ablations["packed_bilstm_stretch"] = {
        "best_epoch": bilstm_train["best_epoch"], "epochs_ran": bilstm_train["epochs_ran"], "best_val_loss": bilstm_train["best_val_loss"],
        "val_intent_acc": round(best_bi["val_intent_acc"] * 100.0, 2), "val_queue_acc": round(best_bi["val_queue_acc"] * 100.0, 2),
        "calibration": bilstm_cal["calibration"], **bilstm_cal["val_summary"],
    }
    print(f"  BiLSTM:      ep={bilstm_train['best_epoch']}/{bilstm_train['epochs_ran']}, val_loss={bilstm_train['best_val_loss']:.4f}, cost=Rs {bilstm_cal['val_summary']['cost_per_1000']:.1f}, fraud={bilstm_cal['val_summary']['f']}, oos={bilstm_cal['val_summary']['oos_auto']}", flush=True)

    torch.save(
        {
            "arch": "TriageBiLSTM",
            "state_dict": bilstm_train["best_state"],
            "hyperparams": {"vocab_size": vocab["uni_vocab_size"], "num_classes": len(classes), "embed_dim": 128, "hidden_dim": 128, "dropout": 0.3},
            "classes": classes,
            "intent_to_queue": intent_to_queue,
            "temperature": bilstm_cal["operating_point"].temperature,
            "best_epoch": bilstm_train["best_epoch"],
        },
        MODELS_DIR / "neural_bilstm.pt",
    )

    chosen_key = "embeddingbag_mlp_core"
    chosen_train = mlp_train
    chosen_cal = mlp_cal
    chosen_hparams = {
        "vocab_size": vocab["vocab_size"], "num_classes": len(classes),
        "embed_dim": 128, "hidden_dim": 128, "dropout": 0.3, "use_max_pool": True, "use_mlp": True,
    }
    neural_ablations["chosen_neural_model"] = chosen_key

    torch.save(
        {
            "arch": "TriageEmbeddingBag",
            "variant": chosen_key,
            "state_dict": chosen_train["best_state"],
            "hyperparams": chosen_hparams,
            "classes": classes,
            "intent_to_queue": intent_to_queue,
            "temperature": chosen_cal["operating_point"].temperature,
            "best_epoch": chosen_train["best_epoch"],
            "seed": SEED,
        },
        MODELS_DIR / "neural.pt",
    )

    hist_df = pd.DataFrame(chosen_train["history"])
    hist_df.to_csv(RESULTS_VAL_DIR / "neural_loss.csv", index=False, lineterminator="\n")
    plot_loss_curve(hist_df, chosen_train["best_epoch"], RESULTS_VAL_DIR / "neural_loss.png")

    save_operating_point("neural", chosen_cal["operating_point"], chosen_cal["val_summary"])

    pred_df = pd.DataFrame({"id": val_ids, "queue": chosen_cal["preds"], "confidence": np.round(chosen_cal["confs"], 5)})
    pred_csv = RESULTS_VAL_DIR / "neural.csv"
    pred_df.to_csv(pred_csv, index=False, lineterminator="\n")
    subprocess.run(
        [
            sys.executable,
            str(CLIENT_DIR / "accept.py"),
            "score",
            "--gold",
            str(SPLITS_DIR / "val.csv"),
            "--pred",
            str(pred_csv),
            "--out",
            str(RESULTS_VAL_DIR / "neural.json"),
        ],
        cwd=ROOT,
        check=True,
    )

    np.savez_compressed(
        RESULTS_VAL_DIR / "val_probs_neural.npz",
        queue_probs=chosen_cal["signals"]["queue_probs"],
        p_oos=chosen_cal["signals"]["p_oos"],
        h_norm=chosen_cal["signals"]["h_norm"],
        oov_ratios=val_oov_ratios,
        class_probs=chosen_cal["signals"]["class_probs"],
    )

    with (RESULTS_VAL_DIR / "neural_ablations.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(neural_ablations, f, indent=2)
        f.write("\n")

    plot_tradeoff_chart()
    print(f"\n[OK] Saved neural model ({chosen_key}), neural_loss.csv/.png, and updated tradeoff_chart.png.", flush=True)


def main() -> None:
    argparse.ArgumentParser(description="Train PyTorch TriageEmbeddingBag & Stretch BiLSTM").parse_args()
    run_neural_suite()


if __name__ == "__main__":
    main()
