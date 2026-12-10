"""Train systems, choose each system's threshold on VALIDATION only, write prediction files.
Frozen-test predictions are written but scored only by `client/accept.py test`."""
import sys, re, csv, json, numpy as np, pandas as pd
sys.path.insert(0, "src")
from common import *
import neural
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

trn, val, te, oos_val, oos_test, intents = load_data(); C = len(intents)
fz = pd.read_csv("data/frozen_test.csv"); fa = pd.read_csv("data/field_a.csv")
ov = pd.read_csv("data/oos_val.csv")
val["id"] = [f"V{i:04d}" for i in range(len(val))]; ov["id"] = [f"O{i:03d}" for i in range(len(ov))]
val_gold = pd.concat([val.assign(queue=val.category.map(queue_of))[["id","text","queue"]],
                      ov.assign(queue="OUT_OF_SCOPE")[["id","text","queue"]]])
trn[["text","category"]].assign(queue=trn.category.map(queue_of)).to_csv("data/splits/train.csv", index=False)
val_gold.to_csv("data/splits/val.csv", index=False)
q_val = np.array([QUEUES.index(queue_of(c)) for c in val.category])

def write(path, ids, routes, conf):
    import os; os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(dict(id=ids, queue=[QUEUES[r] if r >= 0 else "HUMAN" for r in routes], confidence=np.round(conf, 4))).to_csv(path, index=False)

def finish(name, Pf, log):
    """Pf: callable(list_of_texts)-> intent probs."""
    Qv, Qo = queue_probs(Pf(list(val.text)), intents), queue_probs(Pf(list(ov.text)), intents)
    thr, sv, ok = pick_threshold(Qv, q_val, Qo)
    log[name] = dict(threshold=float(thr), val_meets_terms_by_my_scorer=bool(ok))
    for tag, texts, ids, d in [("val", list(val.text) + list(ov.text), list(val_gold.id), "val"),
                                ("field_a", list(fa.text), list(fa.id), "field"),
                                ("final", list(fz.text), list(fz.id), "final")]:
        Q = queue_probs(Pf(texts), intents)
        write(f"results/{d}/{'a_' if d=='field' else ''}{name}.csv", ids, route(Q, thr), Q.max(1))
    print(name, "threshold", thr)

log = {}
# 1. bank's keyword router (reference first)
rules = [(r["queue"], re.compile(r["pattern"], re.I)) for r in csv.DictReader(open("client/keyword_rules.csv"))]
def kw(t):
    for q, p in rules:
        if p.search(t): return q
    return "HUMAN"
for tag, df, d in [("val", val_gold, "val"), ("field_a", fa, "field"), ("final", fz, "final")]:
    import os; os.makedirs(f"results/{d}", exist_ok=True)
    pd.DataFrame(dict(id=df.id, queue=[kw(t) for t in df.text])).to_csv(f"results/{d}/{'a_' if d=='field' else ''}keyword_rules.csv", index=False)

# 2. TF-IDF + LR
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
tfidf_model = LogisticRegression(max_iter=2000, C=20).fit(vec.fit_transform(trn.text), trn.y)
finish("tfidf_lr", lambda x: tfidf_model.predict_proba(vec.transform(x)), log)

# 3/4. custom embeddings: stopwords kept vs removed (unigram, 3-seed average), loss logged
rows = []
for name, keep in [("emb_keepstop", True), ("emb_dropstop", False)]:
    tk = lambda xs, k=keep: [tokens(x, k, False) for x in xs]
    ms = []
    for seed in range(3):
        lg = []
        m, v, r = neural.fit(tk(trn.text), trn.y.values, tk(val.text), val.y.values, C, seed, log=lg)
        ms.append((m, v)); rows += [dict(model=name, seed=seed, epoch=e, train_loss=a, val_loss=b) for e, a, b in r]
    finish(name, lambda x, ms=ms, tk=tk: np.mean([neural.predict_proba(m, [v.enc(t) for t in tk(x)]) for m, v in ms], 0), log)
    import pickle; pickle.dump(dict(ms=ms, keep=keep, intents=intents, thr=log[name]["threshold"]), open(f"results/{name}.pkl", "wb"))
pd.DataFrame(rows).to_csv("results/loss_log.csv", index=False)
json.dump(log, open("results/thresholds.json", "w"), indent=1)
