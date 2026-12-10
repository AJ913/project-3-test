"""Every figure for the README and the presentation, from committed result files.

    python src/visualize.py          # writes results/figures/*.png (about 10 seconds)

Reads only data/splits, data/frozen_test.csv (queue labels only), results/val,
results/field and the saved models. Never scores the frozen test.
"""
import csv
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from settings import DATA, RAW, RESULTS, SPLITS, CLIENT

OUT = RESULTS / "figures"
QUEUES = ["FRAUD", "CARDS", "CHARGES", "TRANSFERS", "TOPUPS", "ACCOUNT", "CASH"]
GOLD = QUEUES + ["OUT_OF_SCOPE"]
PRED = QUEUES + ["HUMAN"]
SYSTEMS = [("keyword", "Keyword router"), ("baseline", "TF-IDF + LR"), ("neural", "Neural (embeddings)")]
# Categorical slots in fixed order (validated: CVD and normal-vision separation pass; contrast
# below 3:1 for slots 2 and 3, so every bar carries a direct value label).
COLORS = {"keyword": "#257de0", "baseline": "#f47230", "neural": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = "Blues"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
                     "axes.spines.top": False, "axes.spines.right": False})


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {OUT / name}")


def label_bars(ax, bars, fmt):
    for b in bars:
        w = b.get_width()
        ax.text(w, b.get_y() + b.get_height() / 2, " " + fmt(w), va="center", fontsize=8, color=TEXT)


def queue_mix():
    imap = {r["intent"]: r["queue"] for r in read(CLIENT / "intent_to_queue.csv")}
    tr = Counter(imap[r["category"]] for r in read(RAW / "banking77_train.csv"))
    fz = Counter(r["queue"] for r in read(DATA / "frozen_test.csv"))
    ntr, nfz = sum(tr.values()), sum(fz.values())
    y = np.arange(len(GOLD))
    fig, ax = plt.subplots(figsize=(8, 5))
    h = 0.38
    b1 = ax.barh(y - h / 2 - 0.01, [tr[q] / ntr for q in GOLD], h, color=COLORS["keyword"], label="Banking77 train (10,003)")
    b2 = ax.barh(y + h / 2 + 0.01, [fz[q] / nfz for q in GOLD], h, color=COLORS["baseline"], label="Frozen test (3,380)")
    label_bars(ax, b1, lambda v: f"{v:.1%}")
    label_bars(ax, b2, lambda v: f"{v:.1%}")
    ax.set_yticks(y, GOLD)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("Share of messages")
    ax.set_title("Queue mix: training has no out-of-scope messages; the frozen test has 8.9%", loc="left")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "data_queue_mix.png")


def intent_counts():
    imap = {r["intent"]: r["queue"] for r in read(CLIENT / "intent_to_queue.csv")}
    c = Counter(r["category"] for r in read(RAW / "banking77_train.csv"))
    items = sorted(c.items(), key=lambda kv: (QUEUES.index(imap[kv[0]]), -kv[1]))
    fig, ax = plt.subplots(figsize=(13, 4.5))
    x = np.arange(len(items))
    colors = ["#ec4647" if imap[i] == "FRAUD" else "#84b9f3" for i, _ in items]
    ax.bar(x, [v for _, v in items], 0.8, color=colors)
    start = 0
    for q in QUEUES:
        n = sum(1 for i, _ in items if imap[i] == q)
        ax.text(start + n / 2 - 0.5, 195, q, ha="center", fontsize=8, color=TEXT)
        if start:
            ax.axvline(start - 0.5, color="#bbbbbb", lw=0.8)
        start += n
    ax.set_xticks([])
    ax.set_ylim(0, 205)
    ax.set_ylabel("Training messages per intent")
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("77 intents grouped by queue (red = FRAUD intents): 35 to 187 messages each", loc="left")
    save(fig, "data_intent_counts.png")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def system_comparison():
    res = {s: load_json(RESULTS / "val" / f"{s}.json") for s, _ in SYSTEMS}
    panels = [
        ("Fraud missed (of 119)", lambda m: m["fraud_missed"], 1, "limit 1", "{:.0f}"),
        ("Out of scope auto-routed (of 100)", lambda m: m["oos_auto"], 10, "limit 10", "{:.0f}"),
        ("Misroutes among auto-routed", lambda m: m["mis"] / m["auto"], 0.03, "limit 3%", "{:.1%}"),
        ("Messages auto-routed", lambda m: m["auto"] / m["n"], 0.70, "floor 70%", "{:.1%}"),
        ("Cost per 1,000 messages (Rs)", lambda m: m["cost"], 12000, "limit Rs 12,000", "Rs {:,.0f}"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.9))
    y = np.arange(len(SYSTEMS))
    for ax, (title, f, limit, lab, fmt) in zip(axes, panels):
        vals = [f(res[s]) for s, _ in SYSTEMS]
        bars = ax.barh(y, vals, 0.6, color=[COLORS[s] for s, _ in SYSTEMS])
        label_bars(ax, bars, lambda v, fmt=fmt: fmt.format(v))
        ax.axvline(limit, color=TEXT2, ls=":", lw=1.2)
        ax.text(limit, len(SYSTEMS) - 0.35, " " + lab, fontsize=8, color=TEXT2, ha="left", va="center")
        ax.set_yticks(y, [n for _, n in SYSTEMS] if ax is axes[0] else [])
        ax.set_ylim(len(SYSTEMS) - 0.1, -0.5)
        ax.set_title(title, fontsize=10, loc="left", pad=8)
        ax.set_xlim(0, max(vals + [limit]) * 1.45)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("The bank's five terms on validation, each system at its own operating point", x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "systems_comparison.png")


def cost_curve():
    fig, ax = plt.subplots(figsize=(9, 5))
    for s, name in SYSTEMS[1:]:
        rows = [r for r in read(RESULTS / "val" / f"{s}_sweep.csv") if abs(float(r["fraud_threshold"]) - 0.05) < 1e-9]
        x = [float(r["threshold"]) for r in rows]
        yv = [float(r["cost_per_1000"]) for r in rows]
        ax.plot(x, yv, "-o", ms=4, lw=2, color=COLORS[s], label=f"{name} (fraud rule 0.05)")
        chosen = json.loads((RESULTS.parent / "config" / "operating_point.json").read_text())["points"][f"{s}_v1"]
        cy = next(v for t, v in zip(x, yv) if abs(t - chosen["threshold"]) < 1e-9)
        ax.plot([chosen["threshold"]], [cy], "o", ms=10, mfc="none", mec=COLORS[s], mew=2)
        ax.annotate(f"chosen {chosen['threshold']:.2f}: Rs {cy:,.0f}", (chosen["threshold"], cy),
                    textcoords="offset points", xytext=(0, 14) if s == "baseline" else (-10, -26), ha="center", fontsize=8, color=TEXT)
    kw = load_json(RESULTS / "val" / "keyword.json")["cost"]
    ax.axhline(12000, color=TEXT2, ls=":", lw=1.2)
    ax.text(0.30, 12250, "Today, a person reads every message: Rs 12,000", fontsize=8, color=TEXT2)
    ax.set_ylim(0, 13500)
    ax.text(0.30, 600, f"Keyword router: Rs {kw:,.0f} (off the chart)", fontsize=8, color=COLORS["keyword"])
    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("Cost per 1,000 messages (Rs)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(color=GRID)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.9))
    ax.set_title("Cost per 1,000 messages against the threshold, on validation", loc="left")
    save(fig, "cost_vs_threshold.png")


def confusion(system, title):
    gold = {r["id"]: r["queue"] for r in read(SPLITS / "val.csv")}
    pred = {r["id"]: r["queue"] for r in read(RESULTS / "val" / f"{system}.csv")}
    m = np.zeros((len(GOLD), len(PRED)), dtype=int)
    for i, g in gold.items():
        m[GOLD.index(g), PRED.index(pred[i])] += 1
    share = m / m.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 6.4))
    ax.imshow(share, cmap=SEQ, vmin=0, vmax=1)
    for r in range(len(GOLD)):
        for c in range(len(PRED)):
            if m[r, c]:
                ax.text(c, r, str(m[r, c]), ha="center", va="center", fontsize=8,
                        color="white" if share[r, c] > 0.55 else TEXT)
    ax.set_xticks(range(len(PRED)), PRED, rotation=35, ha="right")
    ax.set_yticks(range(len(GOLD)), GOLD)
    ax.set_xlabel("Predicted (HUMAN = handed to a person)")
    ax.set_ylabel("Gold queue")
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left", fontsize=10)
    save(fig, f"confusion_{system}.png")


def field_vs_val():
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    y = np.arange(len(SYSTEMS))
    h = 0.38
    for ax, (key, title, fmt) in zip(axes, [("auto", "Messages auto-routed", "{:.0%}"),
                                            ("fraud", "Fraud missed (share of fraud messages)", "{:.1%}")]):
        for k, (split, path, col) in enumerate([("Validation", "val/{}.json", "#2370cd"),
                                                ("Field sample A", "field/a_{}.json", "#9dc8f7")]):
            vals = []
            for s, _ in SYSTEMS:
                m = load_json(RESULTS / path.format(s))
                vals.append(m["auto"] / m["n"] if key == "auto" else m["fraud_missed"] / m["fraud"])
            bars = ax.barh(y + (k - 0.5) * (h + 0.02), vals, h, color=col, label=split)
            label_bars(ax, bars, lambda v, fmt=fmt: fmt.format(v))
        ax.set_yticks(y, [n for _, n in SYSTEMS] if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.set_xlim(0, 1.0 if key == "auto" else 0.45)
    axes[1].legend(frameon=False, loc="lower right")
    fig.suptitle("Other people's wording (field sample A) halves automation; the neural model starts missing fraud",
                 x=0.01, ha="left")
    fig.tight_layout()
    save(fig, "field_a_vs_validation.png")


def embedding_map():
    import torch
    meta = json.loads((RESULTS.parent / "models" / "neural_own_v1_vocab.json").read_text())
    w = torch.load(RESULTS.parent / "models" / "neural_own_v1.pt", weights_only=True)["embed.weight"].numpy()
    groups = {
        "FRAUD": ["stolen", "fraud", "recognise", "unauthorized", "lost", "compromised", "someone", "phone"],
        "CASH": ["atm", "cash", "withdrawal", "machine", "swallowed"],
        "TOPUPS": ["top", "topping", "cheque"],
        "TRANSFERS": ["transfer", "beneficiary", "sent", "receive"],
        "CHARGES": ["fee", "refund", "exchange", "rate", "charged", "twice"],
        "CARDS": ["pin", "contactless", "virtual", "arrive"],
        "ACCOUNT": ["verify", "identity", "address", "close", "funds"],
    }
    vocab = meta["vocab"]
    words = [(q, t) for q, ts in groups.items() for t in ts if t in vocab]
    X = w[[vocab[t] for _, t in words]]
    X = X - X.mean(axis=0)
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    P = X @ vt[:2].T
    palette = ["#ec4647", "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
    fig, ax = plt.subplots(figsize=(9, 7))
    for k, q in enumerate(groups):
        idx = [i for i, (g, _) in enumerate(words) if g == q]
        ax.scatter(P[idx, 0], P[idx, 1], s=60, color=palette[k], edgecolor="white", linewidth=2, label=q, zorder=3)
        for i in idx:
            ax.annotate(words[i][1], P[i], textcoords="offset points", xytext=(5, 4), fontsize=8, color=TEXT)
    ax.axhline(0, color=GRID, lw=1)
    ax.axvline(0, color=GRID, lw=1)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.legend(frameon=False, title="Word chosen as a cue for", fontsize=8, title_fontsize=8, loc="best")
    ax.set_title("Our own learned word vectors (64-d), projected to 2-d with PCA", loc="left")
    save(fig, "embedding_map.png")


def main():
    queue_mix()
    intent_counts()
    system_comparison()
    cost_curve()
    confusion("baseline", "TF-IDF + LR on validation: counts, shaded by share of each gold row")
    confusion("neural", "Neural model on validation: counts, shaded by share of each gold row")
    field_vs_val()
    embedding_map()


if __name__ == "__main__":
    main()
