"""Route one message with a saved model, without training (requirement R7, demo steps D1 to D3).

    python src/predict.py "There is a payment on my card I did not make"
    python src/predict.py ""                          # empty input -> HUMAN
    python src/predict.py --model neural "..."        # use the neural model instead
    python src/predict.py --json "..."                # machine-readable output for the helpdesk

Prints the queue (one of the seven, or HUMAN) and the confidence. The model and its
operating point come from models/ and config/operating_point.json; nothing is trained.
"""
import argparse
import json
import sys

from text import norm

MODELS = ("baseline", "neural")


class Router:
    def __init__(self, model="baseline"):
        if model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}")
        self.model = model
        if model == "baseline":
            import baseline
            self.bundle = baseline.load()
            self.op = baseline.load_op("baseline_v1")
            self._mod = baseline
        else:
            import neural
            self.net, self.meta = neural.load()
            self.op = neural.load_op("neural_v1")
            self._mod = neural

    def _probs_and_known(self, text):
        if self.model == "baseline":
            return self._mod.queue_probs(self.bundle, [text])[0], self._mod.known_words(self.bundle, text)
        return self._mod.queue_probs(self.net, self.meta, [text])[0], self._mod.known_words(self.net, text)

    def route(self, text):
        """Return a dict: queue, confidence, reason, fraud_probability."""
        text = text if isinstance(text, str) else ""
        if not norm(text):
            return {"queue": "HUMAN", "confidence": 0.0, "reason": "empty_input", "fraud_probability": 0.0}
        p, known = self._probs_and_known(text)
        from baseline import decide
        queue, conf = decide(p, self.op, known > 0)
        if known == 0:
            reason = "no_known_words"
        elif queue != "HUMAN":
            reason = "auto_routed"
        elif p["OUT_OF_SCOPE"] >= max(v for k, v in p.items() if k != "OUT_OF_SCOPE"):
            reason = "out_of_scope"
        elif p["FRAUD"] >= self.op["fraud_threshold"]:
            reason = "fraud_doubt"
        else:
            reason = "low_confidence"
        return {"queue": queue, "confidence": round(float(conf), 4), "reason": reason,
                "fraud_probability": round(float(p["FRAUD"]), 4)}


def main():
    ap = argparse.ArgumentParser(description="Route one support message to a queue or HUMAN.")
    ap.add_argument("text", nargs="?", default="")
    ap.add_argument("--model", choices=MODELS, default="baseline")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    out = Router(a.model).route(a.text)
    if a.json:
        print(json.dumps(out))
    else:
        print(f"{out['queue']} {out['confidence']:.2f}  ({out['reason']})")


if __name__ == "__main__":
    sys.exit(main())
