"""Train and evaluate every model under the shared 77-class protocol.

    python scripts/benchmark_all.py                 # all models
    python scripts/benchmark_all.py --only bilstm_c # one model

Writes results/benchmark/: per-model JSON (every run), predictions on the test set,
classification reports, confusion matrices, and the consolidated model_comparison.csv /
benchmark_summary.json. Checkpoints go to artifacts/checkpoints/<model>/ (seed 42 for
neural models). Neural models run with seeds 42, 43, 44; the table reports their mean
and standard deviation. Nothing here reads test labels until a model is fully trained.
"""
from __future__ import annotations

import argparse
import warnings
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from banking77 import data as D  # noqa: E402
from banking77.evaluation import confusion, metrics, per_class, top_confusions  # noqa: E402
from banking77.models.classical import SPECS as CSPECS, ClassicalModel  # noqa: E402
from banking77.models.neural import SPECS as NSPECS, NeuralModel  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)  # sklearn 1.10 C->alpha rename
OUT = ROOT / "results" / "benchmark"
CKPT = ROOT / "artifacts" / "checkpoints"
SEEDS = [42, 43, 44]
FAMILY = {**{k: "classical" for k in CSPECS}, **{k: "neural" for k in NSPECS}}
KEYS = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_precision", "weighted_recall",
        "weighted_f1"]


def dir_size_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 2**20


def latency(model, texts: list[str], n: int = 1000) -> dict:
    for t in texts[:20]:
        model.predict_proba([t])
    times = []
    for t in texts[:n]:
        s = time.perf_counter()
        model.predict_proba([t])
        times.append((time.perf_counter() - s) * 1000)
    s = time.perf_counter()
    model.predict_proba(texts)
    batch = time.perf_counter() - s
    q = np.percentile(times, [50, 95, 99])
    return {"p50_ms": float(q[0]), "p95_ms": float(q[1]), "p99_ms": float(q[2]), "mean_ms": float(np.mean(times)),
            "batch_throughput_per_s": len(texts) / batch, "messages_timed": len(times)}


def save_checkpoint(name, model, labels, extra) -> Path:
    d = CKPT / name
    d.mkdir(parents=True, exist_ok=True)
    meta = {"model_name": name, "kind": model.kind, "num_classes": 77, "label_order": "sorted Banking77 intents",
            "calibrated": False, **extra}
    if model.kind == "classical":
        joblib.dump(model, d / "model.joblib", compress=3)
    else:
        meta["neural"] = model.save(d)
    (d / "labels.json").write_text(json.dumps(labels, indent=0), encoding="utf-8")
    (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return d


def run_one(name: str, data: D.Banking77Data, seed: int):
    ytr, yva, yte = data.y(data.train), data.y(data.val), data.y(data.test)
    model = ClassicalModel(CSPECS[name]) if FAMILY[name] == "classical" else NeuralModel(NSPECS[name], 77, seed)
    t = time.perf_counter()
    model.fit(data.train.texts, ytr, data.val.texts, yva)
    train_s = time.perf_counter() - t
    res = {"seed": seed, "training_time_seconds": train_s}
    for split, texts, y in (("train", data.train.texts, ytr), ("val", data.val.texts, yva)):
        res[split] = metrics(y, model.predict_proba(texts).argmax(1), data.labels)
    p_test = model.predict_proba(data.test.texts)      # test touched only after training is final
    res["test"] = metrics(yte, p_test.argmax(1), data.labels)
    res["generalization_gap_macro_f1"] = res["train"]["macro_f1"] - res["test"]["macro_f1"]
    return model, res, p_test


def write_predictions(name, data, p):
    top = np.argsort(p, 1)[:, ::-1][:, :3]
    df = pd.DataFrame({"id": data.test.ids, "text": data.test.texts, "true_intent": data.test.labels,
                       "predicted_intent": [data.labels[i] for i in top[:, 0]],
                       "confidence": p[np.arange(len(p)), top[:, 0]].round(5),
                       "top3": ["|".join(data.labels[j] for j in r) for r in top]})
    df["correct"] = df.true_intent == df.predicted_intent
    (OUT / "predictions").mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "predictions" / f"{name}_test.csv", index=False)
    return df


def benchmark(name: str, data: D.Banking77Data) -> dict:
    family = FAMILY[name]
    spec = CSPECS.get(name) or NSPECS[name]
    seeds = SEEDS if family == "neural" else [42]
    runs, kept = [], None
    for seed in seeds:
        torch.set_num_threads(4)
        model, res, p_test = run_one(name, data, seed)
        print(f"{name} seed {seed}: val macro F1 {res['val']['macro_f1']:.4f}  test macro F1 "
              f"{res['test']['macro_f1']:.4f}  ({res['training_time_seconds']:.1f}s)", flush=True)
        runs.append(res | {"info": model.info, "hyperparameters": model.hyperparameters()})
        if seed == 42:
            kept = (model, p_test, res)
    model, p_test, res42 = kept
    d = save_checkpoint(name, model, data.labels, {"source": spec.source, "seed": 42, "family": family})
    lat = latency(model, data.test.texts)
    yte = data.y(data.test)
    pred = p_test.argmax(1)
    write_predictions(name, data, p_test)
    cm = confusion(yte, pred, 77)
    (OUT / "confusion_matrices").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cm, index=data.labels, columns=data.labels).to_csv(OUT / "confusion_matrices" / f"{name}.csv")
    (OUT / "reports").mkdir(parents=True, exist_ok=True)
    (OUT / "reports" / f"{name}_classification_report.json").write_text(
        json.dumps(per_class(yte, pred, data.labels), indent=1), encoding="utf-8")
    if family == "neural":
        (OUT / "training_curves").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(model.history).to_csv(OUT / "training_curves" / f"{name}_seed42.csv", index=False)

    def agg(split, k):
        v = [r[split][k] for r in runs]
        return statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0)

    record = {"model_name": name, "family": family, "source": spec.source}
    for k in KEYS:
        record[k], record[f"{k}_std"] = agg("test", k)
    record.update({
        "val_macro_f1": agg("val", "macro_f1")[0], "val_macro_f1_std": agg("val", "macro_f1")[1],
        "train_macro_f1": agg("train", "macro_f1")[0],
        "training_time_seconds": statistics.mean(r["training_time_seconds"] for r in runs),
        "inference_latency_ms": lat["p50_ms"], "inference_p95_ms": lat["p95_ms"],
        "batch_throughput_per_s": lat["batch_throughput_per_s"], "model_size_mb": dir_size_mb(d),
        "generalization_gap": statistics.mean(r["generalization_gap_macro_f1"] for r in runs),
        "evaluation_samples": len(yte), "num_classes": 77,
        "dataset_split": "train: repo A split (8,482) | val: 1,495 | test: official Banking77 test (3,080)",
        "random_seed": seeds if len(seeds) > 1 else seeds[0], "n_runs": len(runs),
    })
    detail = {"record": record, "runs": runs, "latency": lat, "top_confusions": top_confusions(cm, data.labels),
              "checkpoint": str(d.relative_to(ROOT))}
    (OUT / "metrics").mkdir(parents=True, exist_ok=True)
    (OUT / "metrics" / f"{name}.json").write_text(json.dumps(detail, indent=2, default=str), encoding="utf-8")
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    data = D.load()
    leaks = D.leakage_report(data)
    assert not any(leaks.values()), f"leakage between partitions: {leaks}"
    names = a.only or list(CSPECS) + list(NSPECS)
    for n in names:
        benchmark(n, data)
    rows = [json.loads((OUT / "metrics" / f"{n}.json").read_text())["record"]
            for n in list(CSPECS) + list(NSPECS) if (OUT / "metrics" / f"{n}.json").exists()]
    df = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    df.to_csv(OUT / "model_comparison.csv", index=False)
    env = {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
           "sklearn": __import__("sklearn").__version__, "cpu_threads": torch.get_num_threads(),
           "test_sha256": D.TEST_SHA256, "leakage": leaks,
           "partitions": {k: len(getattr(data, k).texts) for k in ("train", "val", "test")}}
    (OUT / "benchmark_summary.json").write_text(json.dumps({"environment": env, "models": rows}, indent=2,
                                                           default=str), encoding="utf-8")
    print(df[["model_name", "val_macro_f1", "macro_f1", "accuracy", "training_time_seconds",
              "inference_latency_ms", "model_size_mb"]].to_string(index=False))


if __name__ == "__main__":
    main()
