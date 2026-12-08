"""The same classifier as src/neural.py, but with our own hand-written embedding
layer instead of nn.EmbeddingBag. Kept in its own file so both can be compared;
src/neural.py is unchanged and still uses nn.EmbeddingBag.

    python src/neural_own.py train                  # saves models/neural_own_v1.pt, results/neural_own_loss.csv
    python src/neural_own.py probs IN.csv OUT.csv
    python src/neural_own.py predict IN.csv OUT.csv [--op neural_own_v1]

Training, vocabulary, stopping rule, seed and decision rule are shared with
src/neural.py, so the only difference between the two models is the embedding layer.
"""
import torch
from torch import nn

import neural
from settings import MODELS, RESULTS


class OwnMeanEmbedding(nn.Module):
    """Our own embedding layer: a learned table with one row per word, and the
    mean of a message's rows. Same idea as nn.EmbeddingBag(mode="mean"), written
    out so every step can be explained.

    ids     : every word id of every message in the batch, one flat list
    offsets : where each message starts in ids
    """

    def __init__(self, vocab_size, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(vocab_size, dim))   # V rows x d columns, N(0, 1)

    def forward(self, ids, offsets):
        vectors = self.weight[ids]                                   # look up one row per word
        lengths = torch.diff(offsets, append=torch.tensor([len(ids)]))
        message = torch.repeat_interleave(torch.arange(len(offsets)), lengths)  # which message each word is in
        sums = torch.zeros(len(offsets), self.weight.shape[1]).index_add(0, message, vectors)
        return sums / lengths.unsqueeze(1).float()                   # mean of the rows, one vector per message

class OwnMeanEmbed(nn.Module):
    def __init__(self, vocab_size, dim, n_classes):
        super().__init__()
        self.embed = OwnMeanEmbedding(vocab_size, dim)
        self.out = nn.Linear(dim, n_classes)

    def forward(self, ids, offsets):
        return self.out(self.embed(ids, offsets))


# Point the shared training and prediction code at this model and its own files.
neural.MeanEmbed = OwnMeanEmbed
neural.MODEL_PATH = MODELS / "neural_own_v1.pt"
neural.VOCAB_PATH = MODELS / "neural_own_v1_vocab.json"
neural.LOSS_PATH = RESULTS / "neural_own_loss.csv"

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "predict" and "--op" not in sys.argv:
        sys.argv += ["--op", "neural_own_v1"]
    neural.main()
