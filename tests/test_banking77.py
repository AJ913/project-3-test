"""Tests for the 77-class benchmark package (src/banking77).

    python -m pytest -q tests/test_banking77.py

The fixtures train small models on the real training split in a few seconds, so the
tests do not depend on checkpoints being committed.
"""
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from banking77 import Banking77Classifier  # noqa: E402
from banking77 import data as D  # noqa: E402
from banking77.evaluation import metrics  # noqa: E402
from banking77.models.classical import SPECS as CSPECS, ClassicalModel  # noqa: E402
from banking77.models.neural import SPECS as NSPECS, NeuralModel  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import benchmark_all  # noqa: E402

if not (ROOT / "data" / "splits" / "train.csv").exists():
    pytest.skip("data/splits missing", allow_module_level=True)


@pytest.fixture(scope="module")
def data():
    return D.load()


def _quick_neural(data, seed=42, epochs=3):
    spec = dataclasses.replace(NSPECS["meanemb_a"], max_epochs=epochs)
    return NeuralModel(spec, 77, seed).fit(data.train.texts, data.y(data.train), data.val.texts, data.y(data.val))


@pytest.fixture(scope="module")
def clf(data, tmp_path_factory):
    model = _quick_neural(data)
    d = tmp_path_factory.mktemp("ckpt")
    benchmark_all.CKPT = d
    path = benchmark_all.save_checkpoint("test_model", model, data.labels, {"source": "test", "seed": 42})
    return Banking77Classifier.load(path)


# ---- data and labels
def test_partitions_have_77_intents_and_expected_sizes(data):
    assert len(data.labels) == 77 and data.labels == sorted(data.labels)
    assert (len(data.train.texts), len(data.val.texts), len(data.test.texts)) == (8482, 1495, 3080)
    assert set(data.val.labels) <= set(data.labels) and set(data.test.labels) == set(data.labels)


def test_test_set_is_balanced_official_banking77(data):
    counts = np.bincount(data.y(data.test), minlength=77)
    assert (counts == 40).all()


def test_no_leakage_between_partitions(data):
    assert D.leakage_report(data) == {"train_val": 0, "train_test": 0, "val_test": 0}


def test_label_strings_are_upstream(data):
    assert "reverted_card_payment?" in data.labels
    assert "out_of_scope" not in data.labels


def test_norm_matches_client_scorer():
    assert D.norm("  I DON'T recognise   this!! ") == "i don t recognise this"


# ---- outputs and interface
def test_output_dimension_and_probabilities(clf, data):
    p = clf.predict_proba(data.test.texts[:50])
    assert p.shape == (50, 77)
    assert np.all(p >= 0) and np.allclose(p.sum(1), 1.0, atol=1e-5)


def test_predict_returns_valid_intent_and_top_k(clf, data):
    r = clf.predict("I want to transfer money to another bank account", top_k=5)
    assert r["status"] == "ok" and r["intent"] in data.labels
    assert len(r["top_predictions"]) == 5 and r["calibrated"] is False
    confs = [t["confidence"] for t in r["top_predictions"]]
    assert confs == sorted(confs, reverse=True) and r["confidence"] == confs[0]


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_empty_text_returns_no_intent(clf, text):
    r = clf.predict(text)
    assert r["intent"] is None and r["status"] == "empty_input"


def test_unknown_words_return_no_intent(clf):
    assert clf.predict("qwzx vbnmk plokij")["status"] == "no_known_words"


@pytest.mark.parametrize("bad", [None, 42, ["text"]])
def test_invalid_input_raises(clf, bad):
    with pytest.raises(TypeError):
        clf.predict(bad)


def test_invalid_top_k_raises(clf):
    with pytest.raises(ValueError):
        clf.predict("my card was stolen", top_k=0)


def test_batch_matches_single_predictions(clf):
    texts = ["my card was stolen", "", "how do I top up by bank transfer?", "what is the exchange rate"]
    batch = clf.predict_batch(texts)
    assert [b["intent"] for b in batch] == [clf.predict(t)["intent"] for t in texts]


def test_prediction_is_deterministic(clf):
    t = "Why was I charged a fee for my card payment?"
    assert clf.predict(t) == clf.predict(t)


def test_checkpoint_round_trip_preserves_label_mapping(clf, data):
    assert clf.labels == data.labels
    meta = clf.meta
    assert meta["num_classes"] == 77 and meta["calibrated"] is False


# ---- reproducibility
def test_same_seed_gives_identical_model(data):
    a = _quick_neural(data, seed=7, epochs=2).predict_proba(data.val.texts[:100])
    b = _quick_neural(data, seed=7, epochs=2).predict_proba(data.val.texts[:100])
    assert np.allclose(a, b)


def test_classical_model_is_77_class(data):
    spec = dataclasses.replace(CSPECS["tfidf_lr_word_b"], max_iter=200)
    m = ClassicalModel(spec).fit(data.train.texts, data.y(data.train), data.val.texts[:200], data.y(data.val)[:200])
    assert m.predict_proba(["my card has not arrived"]).shape == (1, 77)


# ---- metrics
def test_macro_f1_is_computed_over_the_whole_set():
    labels = ["a", "b", "c"]
    y, p = [0, 0, 0, 0, 1, 2], [0, 0, 0, 0, 2, 2]
    m = metrics(y, p, labels)
    # per-class F1: a=1.0, b=0.0, c=2/3 -> macro 0.5556; weighted by support (4,1,1) -> 0.7778
    assert m["macro_f1"] == pytest.approx((1 + 0 + 2 / 3) / 3)
    assert m["weighted_f1"] == pytest.approx((4 * 1 + 0 + 2 / 3) / 6)
    assert m["accuracy"] == pytest.approx(5 / 6)


def test_benchmark_summary_never_invents_numbers():
    f = ROOT / "results" / "benchmark" / "benchmark_summary.json"
    if not f.exists():
        pytest.skip("benchmark not run yet")
    for row in json.loads(f.read_text())["models"]:
        assert row["num_classes"] == 77 and row["evaluation_samples"] == 3080
