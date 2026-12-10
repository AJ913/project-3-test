"""python src/predict.py "my card isn't working"  -> queue or HUMAN (emb_keepstop, 3-seed average, val-chosen threshold)."""
import sys, pickle; sys.path.insert(0, "src")
import numpy as np
from common import *
import neural
d = pickle.load(open("results/emb_keepstop.pkl", "rb")); intents, thr = d["intents"], d["thr"]
def predict(text):
    if not isinstance(text, str) or not TOK.findall(text.lower()): return "HUMAN", 0.0
    P = np.mean([neural.predict_proba(m, [v.enc(tokens(text, True, False))]) for m, v in d["ms"]], 0)
    Q = queue_probs(P, intents)[0]; k = int(Q.argmax())
    return (QUEUES[k] if Q[k] >= thr else "HUMAN"), float(Q[k])
if __name__ == "__main__":
    for t in sys.argv[1:] or ["my card is not working", "", "!!!", "what is the weather in paris"]:
        print(repr(t), "->", *predict(t))
