"""Shared pieces: data, queue map, tokenizer variants, routing/scoring."""
import json, re
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.model_selection import train_test_split

RAW = "data/raw"
SEED = 42
QUEUES = ["FRAUD", "CARDS", "CHARGES", "TRANSFERS", "TOPUPS", "ACCOUNT", "CASH"]

import csv as _csv
MAP = {r["intent"]: r["queue"] for r in _csv.DictReader(open("client/intent_to_queue.csv"))}  # OFFICIAL map

def queue_of(intent):
    return MAP[intent]

def norm(t):                      # same normalisation as client/accept.py leaks
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()

def load_data():
    """train/val from Banking77 train only; frozen test is read-only. Returns
    trn, val(in-domain), te(in-domain frozen), oos_val, oos_test(frozen OOS), intents."""
    tr = pd.read_csv(f"{RAW}/banking77_train.csv")
    intents = sorted(tr.category.unique()); i2id = {c: i for i, c in enumerate(intents)}
    tr["y"] = tr.category.map(i2id); tr["norm"] = tr.text.map(norm)
    fz = pd.read_csv("data/frozen_test.csv"); fa = pd.read_csv("data/field_a.csv")
    banned = set(fz.text.map(norm)) | set(fa.text.map(norm))
    tr = tr.drop_duplicates("norm"); tr = tr[~tr.norm.isin(banned)].reset_index(drop=True)
    trn, val = train_test_split(tr, test_size=0.15, random_state=SEED, stratify=tr.y)
    trn, val = trn.reset_index(drop=True), val.reset_index(drop=True)
    te = fz[fz.source == "banking77_test"].copy().reset_index(drop=True); te["y"] = te.intent.map(i2id)
    oos_val = list(pd.read_csv("data/oos_val.csv").text)
    oos_test = list(fz[fz.source != "banking77_test"].text)
    return trn, val, te, oos_val, oos_test, intents

# ---------- tokenizers (the heart of the custom-embedding question) ----------
TOK = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
STOP = set(ENGLISH_STOP_WORDS)          # includes not/no/never/cannot/nothing...
NEG = {"not", "no", "never", "cannot", "nothing", "nobody", "none", "without"}

def tokens(text, keep_stop=True, bigrams=True):
    t = TOK.findall(text.lower())
    # expand contractions so isn't/don't/can't share the 'not' signal but keep the verb too
    out = []
    for w in t:
        if w.endswith("n't") or w in ("cant", "dont", "wont", "didnt", "isnt", "doesnt"):
            out += [w, "not"]
        else:
            out.append(w)
    if not keep_stop:
        out = [w for w in out if w not in STOP]
    if bigrams:
        out = out + [a + "_" + b for a, b in zip(out, out[1:])]
    return out

# ---------- routing + bank-terms scorer ----------
def queue_probs(P, intents):
    q = np.array([QUEUES.index(queue_of(i)) for i in intents])
    Q = np.zeros((P.shape[0], len(QUEUES)))
    for k in range(len(QUEUES)):
        Q[:, k] = P[:, q == k].sum(1)
    return Q

def route(Q, thr):
    pred = Q.argmax(1); conf = Q.max(1)
    return np.where(conf >= thr, pred, -1)          # -1 = HUMAN

def score(route_in, true_q, route_oos, m_unit=40, h_unit=12, f_unit=2000):
    """route_in: routes for in-domain; true_q: true queue idx; route_oos: routes for OOS."""
    n = len(route_in) + len(route_oos)
    auto_in = route_in >= 0
    mis_in = auto_in & (route_in != true_q)
    fraud_q = QUEUES.index("FRAUD")
    fraud = true_q == fraud_q
    fraud_mis = int((fraud & auto_in & (route_in != fraud_q)).sum())
    oos_auto = int((route_oos >= 0).sum())
    m = int(mis_in.sum()) + oos_auto
    h = int((~auto_in).sum()) + int((route_oos < 0).sum())
    auto = int(auto_in.sum()) + oos_auto
    return dict(n=n, fraud_misrouted=fraud_mis, fraud_total=int(fraud.sum()),
                oos_auto=oos_auto, oos_total=len(route_oos), misroutes=m, human=h,
                auto_share=auto / n, misroute_rate_of_auto=m / max(auto, 1),
                cost_per_1000=(m_unit * m + h_unit * h + f_unit * fraud_mis) / n * 1000)

def meets(s, fraud_total, oos_total):
    return (s["fraud_misrouted"] <= 4 * s["fraud_total"] / 240 and
            s["oos_auto"] <= 30 * s["oos_total"] / 300 and
            s["misroute_rate_of_auto"] <= 0.03 and s["auto_share"] >= 0.70 and
            s["cost_per_1000"] < 12000)

def pick_threshold(Q_in, y_q, Q_oos):
    best = None
    for thr in np.round(np.arange(0.2, 0.99, 0.01), 2):
        s = score(route(Q_in, thr), y_q, route(Q_oos, thr))
        ok = meets(s, 0, 0)
        key = (not ok, s["cost_per_1000"])
        if best is None or key < best[0]:
            best = (key, thr, s, ok)
    return best[1], best[2], best[3]
