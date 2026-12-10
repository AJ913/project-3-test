"""Finer ablation: drop stopwords EXCEPT negations, vs keep all, vs drop all (unigram, 3 seeds, val-selected epochs)."""
import sys; sys.path.insert(0, "src")
import numpy as np
from common import *
import neural
from sklearn.metrics import accuracy_score
trn, val, te, *_ , intents = load_data()
def tk(x, mode):
    t = tokens(x, True, False)
    if mode == "keep_all": return t
    if mode == "drop_all": return [w for w in t if w not in STOP]
    return [w for w in t if w not in STOP or w in NEG or w.endswith("n't")]
neg = np.array([any(w in NEG or w.endswith("n't") for w in tokens(x, True, False)) for x in te.text])
for mode in ["keep_all", "drop_all_but_negations", "drop_all"]:
    a, an = [], []
    for seed in range(3):
        m, v, _ = neural.fit([tk(x, mode) for x in trn.text], trn.y.values, [tk(x, mode) for x in val.text], val.y.values, len(intents), seed)
        P = neural.predict_proba(m, [v.enc(tk(x, mode)) for x in te.text]).argmax(1)
        a.append(accuracy_score(te.y, P)); an.append(accuracy_score(te.y[neg], P[neg]))
    print(f"{mode:24s} test_acc {np.mean(a):.4f}±{np.std(a):.4f}  negation-msgs acc {np.mean(an):.4f}±{np.std(an):.4f}")
