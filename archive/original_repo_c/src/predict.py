"""Role 4: Zero-Retraining Production CLI & Guardrailed Inference Engine (R7, D1-D3).

Aligned with unmodified client/accept.py (`id,queue,confidence` batch CSV output).

Usage:
  python -m src.predict --text "There's a payment on my card I don't recognise."
  python -m src.predict --text ""
  python -m src.predict --text "asdfghjkl 12345 ???"
  python -m src.predict --input-csv data/field_a.csv --output-csv results/field/a_baseline.csv --model baseline
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np

from src.calibration import (
    FRAUD_IDX,
    OPERATING_POINT_PATH,
    OperatingPoint,
    extract_signals,
    input_guardrail_check,
    is_oos_label,
    load_operating_point,
    route_batch,
)

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
MAX_TEXT_CHARS = 2000
WORD_TOKEN_RE = re.compile(r"(?u)\b\w[\w']*\b")


def sanitize_input(text: Optional[str]) -> str:
    if text is None:
        return ""
    s = str(text)
    return s[:MAX_TEXT_CHARS] if len(s) > MAX_TEXT_CHARS else s


def _clean_text(text: str) -> str:
    s = text.lower().replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", s).strip()


def _compute_word_oov_ratios(texts: Sequence[str], vocab: Dict[str, Any]) -> np.ndarray:
    ratios = np.zeros(len(texts), dtype=np.float64)
    for i, t in enumerate(texts):
        toks = WORD_TOKEN_RE.findall(_clean_text(t))
        ratios[i] = 1.0 if not toks else sum(1 for tok in toks if tok not in vocab) / len(toks)
    return ratios


def _top_k_intents(
    class_probs_row: np.ndarray,
    classes: Sequence[str],
    intent_to_queue: Dict[str, str],
    k: int = 3,
) -> List[Dict[str, Any]]:
    order = np.argsort(class_probs_row)[::-1]
    out: List[Dict[str, Any]] = []
    for idx in order:
        cls_name = str(classes[int(idx)])
        if is_oos_label(cls_name):
            continue
        out.append(
            {
                "intent": cls_name,
                "prob": round(float(class_probs_row[int(idx)]), 4),
                "queue": intent_to_queue.get(cls_name, "OUT_OF_SCOPE"),
            }
        )
        if len(out) >= k:
            break
    return out


class TriagePredictor:
    """Zero-retraining predictor supporting baseline, baseline_before, neural, and keyword."""

    def __init__(self, model_name: Optional[str] = None, config_path: Path = OPERATING_POINT_PATH) -> None:
        if model_name == "keyword":
            from src.keyword_router import KeywordRouter

            self.model_key = "keyword"
            self.model_version = "keyword_v1"
            self.op = OperatingPoint()
            self.keyword_router = KeywordRouter()
            return

        self.model_key, self.op, cfg_version = load_operating_point(model_name, config_path)
        self.model_version = f"{self.model_key}_v1" if model_name else cfg_version
        self.keyword_router = None

        if self.model_key in ("baseline", "baseline_before"):
            artifact_name = "baseline.joblib" if self.model_key == "baseline" else "baseline_before.joblib"
            artifact = joblib.load(MODELS_DIR / artifact_name)
            self.vectorizer = artifact["vectorizer"]
            self.classifier = artifact["classifier"]
            self.classes = list(artifact["classes"])
            self.intent_to_queue = dict(artifact["intent_to_queue"])
            if hasattr(self.vectorizer, "transformer_list"):
                self.word_vocab = dict(self.vectorizer.transformer_list)["word"].vocabulary_
            else:
                self.word_vocab = self.vectorizer.vocabulary_
        elif self.model_key == "neural":
            import torch
            from src.neural import TriageEmbeddingBag

            ckpt = torch.load(MODELS_DIR / "neural.pt", map_location="cpu", weights_only=False)
            with (MODELS_DIR / "vocab.json").open("r", encoding="utf-8") as f:
                vocab = json.load(f)
            self.token_to_id = vocab["token_to_id"]
            self.unigram_set = set(vocab["unigram_vocab"])
            self.classes = list(ckpt["classes"])
            self.intent_to_queue = dict(ckpt["intent_to_queue"])
            self.torch_model = TriageEmbeddingBag(**ckpt["hyperparams"])
            self.torch_model.load_state_dict(ckpt["state_dict"])
            self.torch_model.eval()
            self._torch = torch
        else:
            raise ValueError(f"Unsupported model key: {self.model_key}")

    def _infer_logits_and_oov(self, texts: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        if self.model_key in ("baseline", "baseline_before"):
            X = self.vectorizer.transform(texts)
            logits = self.classifier.decision_function(X)
            if logits.ndim == 1:
                logits = np.vstack([-logits, logits]).T
            return logits, _compute_word_oov_ratios(texts, self.word_vocab)

        from src.neural import encode_bag

        torch = self._torch
        tokens: List[int] = []
        offsets: List[int] = []
        cur = 0
        for t in texts:
            ids = encode_bag(t, self.token_to_id, use_bigrams=True)
            offsets.append(cur)
            tokens.extend(ids)
            cur += len(ids)

        with torch.no_grad():
            logits = self.torch_model(
                torch.tensor(tokens, dtype=torch.long),
                torch.tensor(offsets, dtype=torch.long),
            ).numpy()

        oov_ratios = np.zeros(len(texts), dtype=np.float64)
        for i, t in enumerate(texts):
            toks = WORD_TOKEN_RE.findall(_clean_text(t))
            oov_ratios[i] = 1.0 if not toks else sum(1 for tok in toks if tok not in self.unigram_set) / len(toks)
        return logits, oov_ratios

    def predict_one(self, text: str) -> Dict[str, Any]:
        sanitized = sanitize_input(text)

        if self.model_key == "keyword":
            assert self.keyword_router is not None
            res = self.keyword_router.predict_one(sanitized)
            return {
                "queue": res["queue"],
                "confidence": round(float(res["confidence"]), 4),
                "auto_routed": bool(res["auto_routed"]),
                "reason_code": res["reason_code"],
                "fraud_probability": 1.0 if res["queue"] == "FRAUD" else 0.0,
                "entropy_norm": 0.0,
                "top_intents": [],
                "model_version": self.model_version,
            }

        early_guard = input_guardrail_check(sanitized, oov_ratio=0.0)
        if early_guard is not None:
            return {
                "queue": "HUMAN",
                "confidence": 0.0,
                "auto_routed": False,
                "reason_code": early_guard,
                "fraud_probability": 0.0,
                "entropy_norm": 1.0,
                "top_intents": [],
                "model_version": self.model_version,
            }

        logits, oov_ratios = self._infer_logits_and_oov([sanitized])
        if oov_ratios[0] >= 1.0 - 1e-9:
            return {
                "queue": "HUMAN",
                "confidence": 0.0,
                "auto_routed": False,
                "reason_code": "zero_vocab_overlap",
                "fraud_probability": 0.0,
                "entropy_norm": 1.0,
                "top_intents": [],
                "model_version": self.model_version,
            }

        signals = extract_signals(logits, self.classes, self.op.temperature, self.intent_to_queue)
        preds, confs, reasons = route_batch(
            signals["queue_probs"],
            signals["p_oos"],
            signals["h_norm"],
            self.op,
            texts=[sanitized],
            oov_ratios=oov_ratios,
        )

        queue = preds[0]
        return {
            "queue": queue,
            "confidence": round(float(confs[0]), 4),
            "auto_routed": queue != "HUMAN",
            "reason_code": reasons[0],
            "fraud_probability": round(float(signals["queue_probs"][0, FRAUD_IDX]), 4),
            "entropy_norm": round(float(signals["h_norm"][0]), 4),
            "top_intents": _top_k_intents(signals["class_probs"][0], self.classes, self.intent_to_queue, k=3),
            "model_version": self.model_version,
        }

    def predict_batch(self, df: Any) -> Any:
        import pandas as pd

        texts = [sanitize_input(t) for t in df["text"].tolist()]
        ids = df["id"].astype(str).tolist() if "id" in df.columns else [f"row_{i:05d}" for i in range(len(df))]

        if self.model_key == "keyword":
            assert self.keyword_router is not None
            return self.keyword_router.predict_dataframe(df)

        logits, oov_ratios = self._infer_logits_and_oov(texts)
        signals = extract_signals(logits, self.classes, self.op.temperature, self.intent_to_queue)
        preds, confs, _reasons = route_batch(
            signals["queue_probs"],
            signals["p_oos"],
            signals["h_norm"],
            self.op,
            texts=texts,
            oov_ratios=oov_ratios,
        )
        # Official client/accept.py requires exact columns `id,queue` (extra `confidence` allowed)
        return pd.DataFrame(
            {
                "id": ids,
                "queue": preds,
                "confidence": np.round(confs, 5),
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Production auto-triage CLI (zero training)")
    parser.add_argument("--text", nargs="?", const="", default=None, help="Single customer support message to route")
    parser.add_argument("--input-csv", default=None, help="Batch CSV containing 'id' and 'text' columns")
    parser.add_argument("--output-csv", default=None, help="Output CSV path (columns: id,queue,confidence)")
    parser.add_argument(
        "--model",
        default=None,
        choices=["baseline", "baseline_before", "neural", "keyword"],
        help="Model key (defaults to default_model in configs/operating_point.json)",
    )
    args = parser.parse_args()

    predictor = TriagePredictor(model_name=args.model)

    if args.text is not None:
        print(json.dumps(predictor.predict_one(args.text), indent=2))
        return

    if args.input_csv:
        import pandas as pd

        in_path = Path(args.input_csv)
        df = pd.read_csv(in_path)
        out_df = predictor.predict_batch(df)
        out_path = Path(args.output_csv) if args.output_csv else in_path.with_suffix(".preds.csv")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False, lineterminator="\n")
        print(f"[OK] Wrote {len(out_df)} predictions ({predictor.model_version}) to {out_path}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
