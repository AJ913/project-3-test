"""Unified prediction interface for any saved benchmark model.

    from banking77 import Banking77Classifier
    clf = Banking77Classifier.load("artifacts/checkpoints/<model>")
    clf.predict("I want to transfer money to another bank account")

Scores are the model's softmax (neural) or logistic-regression probabilities over the
77 intents. They are NOT calibrated: a score of 0.9 does not mean 90% of such
predictions are right. Each result says so in its "calibrated" field.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from .models.neural import NeuralModel


class Banking77Classifier:
    def __init__(self, model, labels: list[str], meta: dict):
        if len(labels) != 77:
            raise ValueError(f"expected 77 labels, got {len(labels)}")
        self.model, self.labels, self.meta = model, labels, meta

    @classmethod
    def load(cls, directory) -> "Banking77Classifier":
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        labels = json.loads((d / "labels.json").read_text(encoding="utf-8"))
        if meta["kind"] == "classical":
            # Only load checkpoints this project produced: joblib files can run code when loaded.
            model = joblib.load(d / "model.joblib")
        else:
            model = NeuralModel.load(d, meta["neural"])
        return cls(model, labels, meta)

    @property
    def name(self) -> str:
        return self.meta["model_name"]

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        return self.model.predict_proba([self._check(t) for t in texts])

    def predict(self, text: str, top_k: int = 3) -> dict:
        return self.predict_batch([text], top_k)[0]

    def predict_batch(self, texts: list[str], top_k: int = 3) -> list[dict]:
        if isinstance(texts, str):
            raise TypeError("predict_batch takes a list of strings; use predict for one string")
        if not 1 <= top_k <= 77:
            raise ValueError("top_k must be between 1 and 77")
        texts = [self._check(t) for t in texts]
        out: list[dict | None] = [None] * len(texts)
        live = [i for i, t in enumerate(texts) if t.strip() and self.model.known_tokens(t) > 0]
        for i, t in enumerate(texts):
            if i not in set(live):
                reason = "empty_input" if not t.strip() else "no_known_words"
                out[i] = {"intent": None, "confidence": None, "top_predictions": [], "calibrated": False,
                          "status": reason, "model": self.name}
        if live:
            probs = self.model.predict_proba([texts[i] for i in live])
            for i, p in zip(live, probs):
                order = np.argsort(p)[::-1][:top_k]
                top = [{"intent": self.labels[j], "confidence": round(float(p[j]), 4)} for j in order]
                out[i] = {"intent": top[0]["intent"], "confidence": top[0]["confidence"], "top_predictions": top,
                          "calibrated": False, "status": "ok", "model": self.name}
        return out

    @staticmethod
    def _check(text) -> str:
        if not isinstance(text, str):
            raise TypeError(f"text must be a string, got {type(text).__name__}")
        return text
