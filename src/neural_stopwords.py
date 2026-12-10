"""The neural models with protected stopword removal (DEC-012 list), as compared
alternatives. src/neural.py and src/neural_own.py are unchanged.

    python src/neural_stopwords.py library train|probs|predict ...   # nn.EmbeddingBag, models/neural_stop_v1.pt
    python src/neural_stopwords.py own train|probs|predict ...       # our own embedding, models/neural_own_stop_v1.pt

Same vocabulary rule, seed, stopping rule and decision rule as src/neural.py; the
only change is that stopwords (never negations or signal words) are removed first.
"""
import sys

import neural
from settings import MODELS, RESULTS
from stopwords import STOPWORDS, remove_stopwords

WORDS = set(STOPWORDS["safe"])


def tokens(text):
    return remove_stopwords(text, WORDS).split()


def setup(kind):
    neural.tokens = tokens
    if kind == "own":
        import neural_own  # noqa: F401  (swaps in our own embedding layer)
        name = "neural_own_stop"
    else:
        name = "neural_stop"
    neural.MODEL_PATH = MODELS / f"{name}_v1.pt"
    neural.VOCAB_PATH = MODELS / f"{name}_v1_vocab.json"
    neural.LOSS_PATH = RESULTS / f"{name}_loss.csv"
    return name


if __name__ == "__main__":
    kind = sys.argv.pop(1)
    name = setup(kind)
    if len(sys.argv) > 1 and sys.argv[1] == "predict" and "--op" not in sys.argv:
        sys.argv += ["--op", f"{name}_v1"]
    neural.main()
