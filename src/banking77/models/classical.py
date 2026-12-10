"""TF-IDF + logistic regression, in the three configurations the team built.

Each spec reproduces one original implementation's features and settings, trained on
the 77 intents only (the out-of-scope class belongs to the routing application).

  tfidf_lr_word_a        Repo A src/baseline.py (BASELINE in src/settings.py)
  tfidf_lr_word_b        Repo B src/run_final.py
  tfidf_lr_word_c        Repo C src/baseline.py, Stage 2 "baseline_before"
  tfidf_lr_wordchar_c    Repo C Stage 4 "baseline": word + char_wb n-grams + out-of-fold
                         label-noise down-weighting

Repo C chose C from a grid by validation accuracy; that choice is kept and made on
the benchmark's validation split. Repo C's temperature scaling changes confidence,
not the predicted intent, so it is not part of the 77-class comparison.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion

from ..data import norm

SEED = 42


def clean_text_preserve_negation(text: str) -> str:
    """Repo C src/text_utils.py: lower-case, straighten quotes, collapse spaces."""
    s = "" if text is None else str(text).lower()
    s = s.replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", s).strip()


def _vectorizer(kind: str):
    if kind == "a":
        return TfidfVectorizer(preprocessor=norm, ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    if kind == "b":
        return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    word = TfidfVectorizer(preprocessor=clean_text_preserve_negation, ngram_range=(1, 2), sublinear_tf=True,
                           min_df=2, token_pattern=r"(?u)\b\w[\w']*\b")
    if kind == "c_word":
        return word
    char = TfidfVectorizer(preprocessor=clean_text_preserve_negation, analyzer="char_wb", ngram_range=(3, 5),
                           sublinear_tf=True, min_df=3)
    return FeatureUnion([("word", word), ("char", char)])


@dataclass
class ClassicalSpec:
    name: str
    vectorizer: str
    c_grid: tuple = (10.0,)
    class_weight: str | None = None
    max_iter: int = 2000
    oof_noise: bool = False
    source: str = ""
    notes: dict = field(default_factory=dict)


SPECS = {
    "tfidf_lr_word_a": ClassicalSpec("tfidf_lr_word_a", "a", (10.0,), None, 2000, False,
                                     "Repo A src/baseline.py"),
    "tfidf_lr_word_b": ClassicalSpec("tfidf_lr_word_b", "b", (20.0,), None, 2000, False,
                                     "Repo B src/run_final.py"),
    "tfidf_lr_word_c": ClassicalSpec("tfidf_lr_word_c", "c_word", (2.0, 4.0, 6.0, 8.0), "balanced", 1000, False,
                                     "Repo C src/baseline.py (baseline_before)"),
    "tfidf_lr_wordchar_c": ClassicalSpec("tfidf_lr_wordchar_c", "c_char", (4.0, 6.0, 8.0), "balanced", 1000, True,
                                         "Repo C src/baseline.py (baseline, Stage 4)"),
}


def oof_noise_weights(X, y: np.ndarray, C: float = 4.0, downweight: float = 0.25, seed: int = SEED):
    """Repo C compute_oof_noise_weights: down-weight training rows that 5-fold out-of-fold
    predictions confidently assign to another intent."""
    n_cls = int(y.max()) + 1
    oof = np.zeros((len(y), n_cls))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000).fit(X[tr], y[tr])
        oof[np.ix_(va, clf.classes_)] = clf.predict_proba(X[va])
    p_given = oof[np.arange(len(y)), y]
    pred = oof.argmax(1)
    thr = np.array([oof[y == c, c].mean() for c in range(n_cls)])
    noisy = (pred != y) & (oof.max(1) >= thr[pred] * 0.90) & (p_given < 0.25)
    w = np.ones(len(y))
    w[noisy] = downweight
    return w, int(noisy.sum())


class ClassicalModel:
    kind = "classical"

    def __init__(self, spec: ClassicalSpec):
        self.spec = spec
        self.vec = None
        self.clf = None
        self.info: dict = {}

    def fit(self, texts, y, val_texts, val_y):
        y, val_y = np.asarray(y), np.asarray(val_y)
        self.vec = _vectorizer(self.spec.vectorizer)
        X = self.vec.fit_transform(texts)
        Xv = self.vec.transform(val_texts)
        weights = None
        if self.spec.oof_noise:
            weights, n_noisy = oof_noise_weights(X, y)
            self.info["noisy_rows_downweighted"] = n_noisy
        best = None
        for c in self.spec.c_grid:
            clf = LogisticRegression(C=c, class_weight=self.spec.class_weight, max_iter=self.spec.max_iter,
                                     random_state=SEED).fit(X, y, sample_weight=weights)
            acc = float((clf.predict(Xv) == val_y).mean())
            self.info.setdefault("val_accuracy_by_C", {})[str(c)] = acc
            if best is None or acc > best[0]:
                best = (acc, c, clf)
        _, self.info["C"], self.clf = best
        return self

    def predict_proba(self, texts) -> np.ndarray:
        return self.clf.predict_proba(self.vec.transform(list(texts)))

    def known_tokens(self, text: str) -> int:
        vec = dict(self.vec.transformer_list)["word"] if isinstance(self.vec, FeatureUnion) else self.vec
        analyzer = vec.build_analyzer()
        return sum(t in vec.vocabulary_ for t in analyzer(text))

    def hyperparameters(self) -> dict:
        s = self.spec
        return {"features": s.vectorizer, "C_grid": list(s.c_grid), "C": self.info.get("C"),
                "class_weight": s.class_weight, "max_iter": s.max_iter, "oof_noise_weighting": s.oof_noise,
                "solver": "lbfgs"}
