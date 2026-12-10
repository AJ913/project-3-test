"""Smoke, guardrail, contract, and official client/accept.py tests."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from src.predict import TriagePredictor

ROOT = Path(__file__).resolve().parents[1]
VALID_OUTPUTS = {"FRAUD", "CARDS", "CHARGES", "TRANSFERS", "TOPUPS", "ACCOUNT", "CASH", "HUMAN"}
REQUIRED_KEYS = {
    "queue",
    "confidence",
    "auto_routed",
    "reason_code",
    "fraud_probability",
    "entropy_norm",
    "top_intents",
    "model_version",
}


@pytest.fixture(scope="module")
def baseline_predictor() -> TriagePredictor:
    return TriagePredictor(model_name="baseline")


@pytest.fixture(scope="module")
def neural_predictor() -> TriagePredictor:
    return TriagePredictor(model_name="neural")


@pytest.mark.parametrize("bad_text", ["", "     ", "\t\n", "1234567890", "??? !!! ###", "a"])
def test_empty_or_invalid_inputs_go_to_human(
    baseline_predictor: TriagePredictor, neural_predictor: TriagePredictor, bad_text: str
) -> None:
    for pred in (baseline_predictor, neural_predictor):
        out = pred.predict_one(bad_text)
        assert REQUIRED_KEYS.issubset(out.keys())
        assert out["queue"] == "HUMAN"
        assert out["auto_routed"] is False
        assert out["confidence"] == 0.0
        assert out["reason_code"] == "empty_or_invalid_input"


def test_zero_vocab_nonsense_goes_to_human(
    baseline_predictor: TriagePredictor, neural_predictor: TriagePredictor
) -> None:
    nonsense = "asdfghjkl qwertyuiop zxcvbnm 12345 ???"
    for pred in (baseline_predictor, neural_predictor):
        out = pred.predict_one(nonsense)
        assert out["queue"] == "HUMAN"
        assert out["auto_routed"] is False
        assert out["reason_code"] == "zero_vocab_overlap"


def test_unicode_emoji_and_long_text_do_not_crash(baseline_predictor: TriagePredictor) -> None:
    long_msg = ("My debit card payment was declined 💳🔥 " * 300) + " नमस्ते"
    out = baseline_predictor.predict_one(long_msg)
    assert REQUIRED_KEYS.issubset(out.keys())
    assert out["queue"] in VALID_OUTPUTS


def test_fraud_and_multi_intent_safety_veto(
    baseline_predictor: TriagePredictor, neural_predictor: TriagePredictor
) -> None:
    fraud_msgs = [
        "There's a payment on my card I don't recognise.",
        "My card was stolen at the airport please freeze it right now!",
        "Why was I charged Rs 500 AND how do I block my stolen card?",
    ]
    for pred in (baseline_predictor, neural_predictor):
        for msg in fraud_msgs:
            out = pred.predict_one(msg)
            assert out["queue"] in {"FRAUD", "HUMAN"}, f"{pred.model_key} misrouted fraud '{msg}' to {out['queue']}"


def test_oos_message_defers_to_human(
    baseline_predictor: TriagePredictor, neural_predictor: TriagePredictor
) -> None:
    oos_msgs = [
        "What is the weather forecast in Tokyo tomorrow?",
        "Tell me a funny knock knock joke about penguins.",
    ]
    for pred in (baseline_predictor, neural_predictor):
        for msg in oos_msgs:
            out = pred.predict_one(msg)
            assert out["queue"] == "HUMAN", f"{pred.model_key} auto-routed OOS '{msg}' to {out['queue']}"


def test_in_scope_clear_message_routes_with_top_intents(baseline_predictor: TriagePredictor) -> None:
    out = baseline_predictor.predict_one("I was trying to use contactless earlier, but it didn't work.")
    assert REQUIRED_KEYS.issubset(out.keys())
    assert out["queue"] == "CARDS"
    assert out["auto_routed"] is True
    assert len(out["top_intents"]) == 3


def test_inference_latency_under_one_second(
    baseline_predictor: TriagePredictor, neural_predictor: TriagePredictor
) -> None:
    msg = "There is an extra charge on my statement I want refunded."
    for pred in (baseline_predictor, neural_predictor):
        t0 = time.perf_counter()
        out = pred.predict_one(msg)
        elapsed = time.perf_counter() - t0
        assert out["queue"] in VALID_OUTPUTS
        assert elapsed < 1.0, f"{pred.model_key} warm inference took {elapsed:.3f}s (>= 1.0s)"


def test_cli_single_message_and_empty_string() -> None:
    proc_valid = subprocess.run(
        [sys.executable, "-m", "src.predict", "--text", "There's a payment on my card I don't recognise."],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc_valid.stdout)
    assert REQUIRED_KEYS.issubset(payload.keys())
    assert payload["queue"] in {"FRAUD", "HUMAN"}

    proc_empty = subprocess.run(
        [sys.executable, "-m", "src.predict", "--text", ""],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    empty_payload = json.loads(proc_empty.stdout)
    assert empty_payload["queue"] == "HUMAN"
    assert empty_payload["confidence"] == 0.0


def test_official_client_leak_check_passes() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "client/accept.py",
            "leaks",
            "--train",
            "data/splits/train.csv",
            "--val",
            "data/splits/val.csv",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Leak check passed" in proc.stdout


def test_no_premature_frozen_test_log() -> None:
    """Guardrail ensuring frozen test is never run accidentally during normal test runs."""
    proc = subprocess.run(
        [sys.executable, "-m", "src.evaluate", "--run-frozen-test"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "confirm-freeze" in (proc.stdout + proc.stderr)
