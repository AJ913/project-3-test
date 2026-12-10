"""Guardrail, contract and reproducibility tests.  Run:  python -m pytest -q"""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from predict import Router  # noqa: E402

VALID = {"FRAUD", "CARDS", "CHARGES", "TRANSFERS", "TOPUPS", "ACCOUNT", "CASH", "HUMAN"}


@pytest.fixture(scope="module", params=["baseline", "neural"])
def router(request):
    return Router(request.param)


@pytest.mark.parametrize("text", ["", "   ", "\t\n", "??? !!! ###"])
def test_empty_input_goes_to_human(router, text):
    out = router.route(text)
    assert out["queue"] == "HUMAN" and out["confidence"] == 0.0


def test_nonsense_goes_to_human(router):
    assert router.route("asdfghjkl qwertyuiop zxcvbnm")["queue"] == "HUMAN"


@pytest.mark.parametrize("text", ["What is the weather forecast in Tokyo tomorrow?",
                                  "Tell me a funny joke about penguins."])
def test_out_of_scope_goes_to_human(router, text):
    assert router.route(text)["queue"] == "HUMAN"


@pytest.mark.parametrize("text", ["There's a payment on my card I don't recognise.",
                                  "My card was stolen at the airport please freeze it right now!",
                                  "There is a cash withdrawal on my statement that I did not make"])
def test_fraud_never_in_another_queue(router, text):
    assert router.route(text)["queue"] in {"FRAUD", "HUMAN"}


def test_clear_message_is_auto_routed():
    out = Router("baseline").route("I was trying to use contactless earlier, but it didn't work.")
    assert out["queue"] == "CARDS" and out["reason"] == "auto_routed"


def test_long_and_unicode_input_does_not_crash(router):
    out = router.route(("My card payment was declined 💳 " * 300) + " नमस्ते")
    assert out["queue"] in VALID


def test_warm_prediction_under_one_second(router):
    t0 = time.perf_counter()
    router.route("There is an extra charge on my statement I want refunded.")
    assert time.perf_counter() - t0 < 1.0


def test_cli_prints_queue_and_handles_empty_string():
    run = lambda *args: subprocess.run([sys.executable, "src/predict.py", "--json", *args], cwd=ROOT,
                                       capture_output=True, text=True, check=True).stdout
    assert json.loads(run("I lost my card"))["queue"] in VALID
    assert json.loads(run(""))["queue"] == "HUMAN"


def test_leak_check_passes():
    out = subprocess.run([sys.executable, "client/accept.py", "leaks", "--train", "data/splits/train.csv",
                          "--val", "data/splits/val.csv"], cwd=ROOT, capture_output=True, text=True).stdout
    assert "Leak check passed" in out


def test_client_files_are_unchanged():
    out = subprocess.run(["git", "status", "--porcelain", "client/"], cwd=ROOT, capture_output=True, text=True).stdout
    assert out.strip() == ""


def test_saved_predictions_match_saved_model():
    """results/val/baseline.csv must be what the committed model and operating point produce."""
    import baseline
    bundle, op = baseline.load(), baseline.load_op("baseline_v1")
    gold = list(csv.DictReader(open(ROOT / "data/splits/val.csv", encoding="utf-8")))[:200]
    saved = {r["id"]: r["queue"] for r in csv.DictReader(open(ROOT / "results/val/baseline.csv", encoding="utf-8"))}
    probs = baseline.queue_probs(bundle, [r["text"] for r in gold])
    for r, p in zip(gold, probs):
        assert baseline.decide(p, op, baseline.known_words(bundle, r["text"]) > 0)[0] == saved[r["id"]]


def test_no_frozen_test_run_before_the_freeze():
    log = ROOT / "results" / "test_runs.log"
    tags = subprocess.run(["git", "tag", "--list", "v1-freeze"], cwd=ROOT, capture_output=True, text=True).stdout
    assert tags.strip() or not log.exists()
