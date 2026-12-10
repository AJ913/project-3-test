"""Role 2: Classical ML Baseline (TF-IDF + Multinomial Logistic Regression).

Aligned with unmodified client/accept.py (`id,queue,confidence` CSVs, `OUT_OF_SCOPE` gold).

Produces:
  - Stage 2 Reference Baseline (`baseline_before`): Word (1,2) TF-IDF + Balanced 78-class LR
    (77 intents + 100 data/oos_train.csv) + Temperature Scaling + 4-Stage Bayes-Risk Cascade.
  - Stage 4 Controlled Improvement (`baseline` / `baseline_after`): Word(1,2) + Char_wb(3,5)
    FeatureUnion + Train-only Ying & Thomas OOF Confident Learning noise down-weighting.
  - Mandatory PROVE Ablations (Alts A, B, C, D) saved in results/val/ablations.json.
  - One-command trade-off chart regeneration (`python -m src.baseline --plot-tradeoff`).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion

from src.calibration import (
    OOS_LABEL,
    extract_signals,
    fit_temperature,
    is_oos_label,
    load_intent_to_queue,
    optimize_operating_point,
    plot_tradeoff_chart,
    route_batch,
    save_operating_point,
    set_default_model,
)
from src.text_utils import clean_text_preserve_negation

ROOT = Path(__file__).resolve().parents[1]
CLIENT_DIR = ROOT / "client"
DATA_DIR = ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits"
MODELS_DIR = ROOT / "models"
RESULTS_VAL_DIR = ROOT / "results" / "val"


def build_vectorizer(use_char_ngrams: bool = True) -> Any:
    word_vec = TfidfVectorizer(
        preprocessor=clean_text_preserve_negation,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=2,
        token_pattern=r"(?u)\b\w[\w']*\b",
    )
    if not use_char_ngrams:
        return word_vec
    char_vec = TfidfVectorizer(
        preprocessor=clean_text_preserve_negation,
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        min_df=3,
    )
    return FeatureUnion([("word", word_vec), ("char", char_vec)])


def compute_oov_ratios(vectorizer: Any, texts: Sequence[str]) -> np.ndarray:
    word_vec = dict(vectorizer.transformer_list)["word"] if isinstance(vectorizer, FeatureUnion) else vectorizer
    vocab = word_vec.vocabulary_
    token_re = re.compile(r"(?u)\b\w[\w']*\b")
    ratios = np.zeros(len(texts), dtype=np.float64)
    for i, t in enumerate(texts):
        toks = token_re.findall(clean_text_preserve_negation(t))
        ratios[i] = 1.0 if not toks else sum(1 for tok in toks if tok not in vocab) / len(toks)
    return ratios


def compute_oof_noise_weights(
    X_train: Any,
    y_train: np.ndarray,
    C: float = 4.0,
    n_splits: int = 5,
    downweight: float = 0.25,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Ying & Thomas (2022) Out-of-Fold Confident Learning noise down-weighting strictly on Train."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    classes = np.unique(y_train)
    cls_to_i = {c: idx for idx, c in enumerate(classes)}
    y_int = np.array([cls_to_i[c] for c in y_train], dtype=np.int64)
    oof_probs = np.zeros((len(y_train), len(classes)), dtype=np.float64)

    for tr_i, va_i in skf.split(X_train, y_int):
        clf = LogisticRegression(C=C, class_weight="balanced", solver="lbfgs", max_iter=1000)
        clf.fit(X_train[tr_i], y_int[tr_i])
        oof_probs[va_i] = clf.predict_proba(X_train[va_i])

    p_given = oof_probs[np.arange(len(y_int)), y_int]
    pred_int = np.argmax(oof_probs, axis=1)
    p_pred = np.max(oof_probs, axis=1)

    class_thresholds = np.array([float(np.mean(oof_probs[y_int == c, c])) for c in range(len(classes))])
    is_oos = np.array([is_oos_label(str(c)) for c in y_train], dtype=bool)
    suspected_noise = (~is_oos) & (pred_int != y_int) & (p_pred >= class_thresholds[pred_int] * 0.90) & (p_given < 0.25)

    weights = np.ones(len(y_train), dtype=np.float64)
    weights[suspected_noise] = downweight

    audit = {
        "n_train": int(len(y_train)),
        "n_suspected_noise": int(np.sum(suspected_noise)),
        "suspected_noise_pct": round(float(np.mean(suspected_noise[~is_oos])) * 100.0, 2),
        "downweight_factor": downweight,
        "oof_intent_acc": round(float(np.mean(pred_int[~is_oos] == y_int[~is_oos])) * 100.0, 2),
    }
    return weights, audit


def fit_and_calibrate_lr(
    train_texts: Sequence[str],
    train_labels: Sequence[str],
    val_texts: Sequence[str],
    val_labels: Sequence[str],
    val_queues: Sequence[str],
    *,
    use_char_ngrams: bool = True,
    class_weight: Optional[str] = "balanced",
    use_oof_noise_defense: bool = False,
    single_threshold_only: bool = False,
    c_grid: Sequence[float] = (2.0, 4.0, 6.0, 8.0),
) -> Dict[str, Any]:
    vec = build_vectorizer(use_char_ngrams=use_char_ngrams)
    X_tr = vec.fit_transform(train_texts)
    X_va = vec.transform(val_texts)

    y_tr = np.asarray(train_labels)
    sample_weights = None
    noise_audit: Optional[Dict[str, Any]] = None
    if use_oof_noise_defense:
        sample_weights, noise_audit = compute_oof_noise_weights(X_tr, y_tr, C=4.0)

    in_mask = np.array([q != OOS_LABEL for q in val_queues])
    val_labels_arr = np.asarray(val_labels)

    best_c = None
    best_clf = None
    best_val_acc = -1.0
    for c_val in c_grid:
        clf = LogisticRegression(C=float(c_val), class_weight=class_weight, solver="lbfgs", max_iter=1000)
        clf.fit(X_tr, y_tr, sample_weight=sample_weights)
        val_preds = clf.predict(X_va)
        acc = float(np.mean(val_preds[in_mask] == val_labels_arr[in_mask]))
        if acc > best_val_acc:
            best_val_acc = acc
            best_c = float(c_val)
            best_clf = clf

    assert best_clf is not None and best_c is not None
    classes = list(best_clf.classes_)
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    val_y_idx = np.array([cls_to_idx.get(lbl, -1) for lbl in val_labels], dtype=np.int64)

    val_logits = best_clf.decision_function(X_va)
    if val_logits.ndim == 1:
        val_logits = np.vstack([-val_logits, val_logits]).T

    best_t, cal_stats = fit_temperature(val_logits, val_y_idx)
    i2q = load_intent_to_queue()
    signals = extract_signals(val_logits, classes, best_t, i2q)
    oov_ratios = compute_oov_ratios(vec, val_texts)

    op, val_summary = optimize_operating_point(
        signals["queue_probs"],
        signals["p_oos"],
        signals["h_norm"],
        val_queues,
        temperature=best_t,
        texts=val_texts,
        oov_ratios=oov_ratios,
        enforce_bayes_cost=not single_threshold_only,
        enable_lexical_fraud_veto=not single_threshold_only,
        single_threshold_only=single_threshold_only,
    )

    preds, confs, reasons = route_batch(
        signals["queue_probs"],
        signals["p_oos"],
        signals["h_norm"],
        op,
        texts=val_texts,
        oov_ratios=oov_ratios,
    )

    return {
        "vectorizer": vec,
        "classifier": best_clf,
        "classes": classes,
        "best_C": best_c,
        "val_in_scope_intent_acc": round(best_val_acc * 100.0, 2),
        "calibration": cal_stats,
        "noise_audit": noise_audit,
        "operating_point": op,
        "val_summary": val_summary,
        "val_signals": signals,
        "val_oov_ratios": oov_ratios,
        "val_preds": preds,
        "val_confs": confs,
        "val_reasons": reasons,
    }


def score_with_official_accept(gold_csv: Path, pred_df: pd.DataFrame, pred_csv: Path, score_json: Path) -> Dict[str, Any]:
    pred_csv.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(pred_csv, index=False, lineterminator="\n")
    subprocess.run(
        [
            sys.executable,
            str(CLIENT_DIR / "accept.py"),
            "score",
            "--gold",
            str(gold_csv),
            "--pred",
            str(pred_csv),
            "--out",
            str(score_json),
        ],
        cwd=ROOT,
        check=True,
    )
    with score_json.open("r", encoding="utf-8") as f:
        return json.load(f)


def run_training_and_ablations() -> None:
    train_df = pd.read_csv(SPLITS_DIR / "train.csv")
    val_df = pd.read_csv(SPLITS_DIR / "val.csv")
    oos_train_raw = pd.read_csv(DATA_DIR / "oos_train.csv")
    oos_train_df = pd.DataFrame(
        {
            "id": [f"OOSTR{i:03d}" for i in range(1, len(oos_train_raw) + 1)],
            "text": oos_train_raw["text"].astype(str),
            "queue": oos_train_raw["queue"].astype(str),
            "intent": "out_of_scope",
            "source": "clinc150_oos_train",
        }
    )

    train_78_df = pd.concat([train_df, oos_train_df], ignore_index=True)

    val_texts = val_df["text"].astype(str).tolist()
    val_intents = val_df["intent"].astype(str).tolist()
    val_queues = val_df["queue"].astype(str).tolist()
    val_ids = val_df["id"].astype(str).tolist()

    ablations: Dict[str, Any] = {}

    print("\n=== [Alt A] Train directly on 7 queues (+OUT_OF_SCOPE) vs 77 intents -> marginalize ===", flush=True)
    alt_a = fit_and_calibrate_lr(
        train_78_df["text"].astype(str).tolist(),
        train_78_df["queue"].astype(str).tolist(),
        val_texts,
        val_queues,
        val_queues,
        use_char_ngrams=False,
        class_weight="balanced",
    )
    ablations["alt_a_direct_7queues"] = {"best_C": alt_a["best_C"], "calibration": alt_a["calibration"], **alt_a["val_summary"]}
    print(f"  Alt A: cost=Rs {alt_a['val_summary']['cost_per_1000']:.1f}, auto={alt_a['val_summary']['auto_rate']*100:.2f}%, mis={alt_a['val_summary']['misroute_rate']*100:.2f}%, fraud={alt_a['val_summary']['f']}, oos={alt_a['val_summary']['oos_auto']}", flush=True)

    print("\n=== [Alt B] Pure oos-threshold (77 classes, NO oos_train) ===", flush=True)
    alt_b = fit_and_calibrate_lr(
        train_df["text"].astype(str).tolist(),
        train_df["intent"].astype(str).tolist(),
        val_texts,
        val_intents,
        val_queues,
        use_char_ngrams=False,
        class_weight="balanced",
    )
    ablations["alt_b_77classes_no_oos_train"] = {
        "best_C": alt_b["best_C"],
        "val_in_scope_intent_acc": alt_b["val_in_scope_intent_acc"],
        "calibration": alt_b["calibration"],
        **alt_b["val_summary"],
    }
    print(f"  Alt B: cost=Rs {alt_b['val_summary']['cost_per_1000']:.1f}, auto={alt_b['val_summary']['auto_rate']*100:.2f}%, mis={alt_b['val_summary']['misroute_rate']*100:.2f}%, fraud={alt_b['val_summary']['f']}, oos={alt_b['val_summary']['oos_auto']}", flush=True)

    print("\n=== [Alt C] Unweighted 78-class LR (no class_weight='balanced') ===", flush=True)
    alt_c = fit_and_calibrate_lr(
        train_78_df["text"].astype(str).tolist(),
        train_78_df["intent"].astype(str).tolist(),
        val_texts,
        val_intents,
        val_queues,
        use_char_ngrams=False,
        class_weight=None,
    )
    ablations["alt_c_unweighted_78classes"] = {
        "best_C": alt_c["best_C"],
        "val_in_scope_intent_acc": alt_c["val_in_scope_intent_acc"],
        "calibration": alt_c["calibration"],
        **alt_c["val_summary"],
    }
    print(f"  Alt C: cost=Rs {alt_c['val_summary']['cost_per_1000']:.1f}, auto={alt_c['val_summary']['auto_rate']*100:.2f}%, mis={alt_c['val_summary']['misroute_rate']*100:.2f}%, fraud={alt_c['val_summary']['f']}, oos={alt_c['val_summary']['oos_auto']}", flush=True)

    print("\n=== [Alt D] Single symmetric threshold tau (no fraud veto, no entropy/OOS gate) ===", flush=True)
    alt_d = fit_and_calibrate_lr(
        train_78_df["text"].astype(str).tolist(),
        train_78_df["intent"].astype(str).tolist(),
        val_texts,
        val_intents,
        val_queues,
        use_char_ngrams=False,
        class_weight="balanced",
        single_threshold_only=True,
    )
    ablations["alt_d_single_threshold"] = {
        "best_C": alt_d["best_C"],
        "tau_single": alt_d["operating_point"].tau_main,
        "val_in_scope_intent_acc": alt_d["val_in_scope_intent_acc"],
        "calibration": alt_d["calibration"],
        **alt_d["val_summary"],
    }
    print(f"  Alt D (tau={alt_d['operating_point'].tau_main}): cost=Rs {alt_d['val_summary']['cost_per_1000']:.1f}, auto={alt_d['val_summary']['auto_rate']*100:.2f}%, mis={alt_d['val_summary']['misroute_rate']*100:.2f}%, fraud={alt_d['val_summary']['f']}, oos={alt_d['val_summary']['oos_auto']}", flush=True)

    print("\n=== [Stage 2 Baseline (BEFORE Stage 4 Change)] Word(1,2) TF-IDF + Balanced 78-class LR + Bayes Gate ===", flush=True)
    base_before = fit_and_calibrate_lr(
        train_78_df["text"].astype(str).tolist(),
        train_78_df["intent"].astype(str).tolist(),
        val_texts,
        val_intents,
        val_queues,
        use_char_ngrams=False,
        class_weight="balanced",
        use_oof_noise_defense=False,
    )
    ablations["stage2_baseline_word_only"] = {
        "best_C": base_before["best_C"],
        "val_in_scope_intent_acc": base_before["val_in_scope_intent_acc"],
        "calibration": base_before["calibration"],
        **base_before["val_summary"],
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_VAL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "vectorizer": base_before["vectorizer"],
            "classifier": base_before["classifier"],
            "classes": base_before["classes"],
            "intent_to_queue": load_intent_to_queue(),
            "temperature": base_before["operating_point"].temperature,
            "best_C": base_before["best_C"],
            "variant": "word_only_before",
        },
        MODELS_DIR / "baseline_before.joblib",
    )
    save_operating_point("baseline_before", base_before["operating_point"], base_before["val_summary"])
    pred_before_df = pd.DataFrame(
        {"id": val_ids, "queue": base_before["val_preds"], "confidence": np.round(base_before["val_confs"], 5)}
    )
    score_with_official_accept(
        SPLITS_DIR / "val.csv",
        pred_before_df,
        RESULTS_VAL_DIR / "baseline_before.csv",
        RESULTS_VAL_DIR / "baseline_before.json",
    )
    np.savez_compressed(
        RESULTS_VAL_DIR / "val_probs_baseline_before.npz",
        queue_probs=base_before["val_signals"]["queue_probs"],
        p_oos=base_before["val_signals"]["p_oos"],
        h_norm=base_before["val_signals"]["h_norm"],
        oov_ratios=base_before["val_oov_ratios"],
        class_probs=base_before["val_signals"]["class_probs"],
    )

    print("\n=== [Stage 4 Controlled Change] Word(1,2) + Char_wb(3,5) + Train-Only Ying & Thomas OOF Noise Weighting ===", flush=True)
    base_after = fit_and_calibrate_lr(
        train_78_df["text"].astype(str).tolist(),
        train_78_df["intent"].astype(str).tolist(),
        val_texts,
        val_intents,
        val_queues,
        use_char_ngrams=True,
        class_weight="balanced",
        use_oof_noise_defense=True,
        c_grid=(4.0, 6.0, 8.0),
    )
    ablations["stage4_baseline_char_oof_noise"] = {
        "best_C": base_after["best_C"],
        "val_in_scope_intent_acc": base_after["val_in_scope_intent_acc"],
        "calibration": base_after["calibration"],
        "noise_audit": base_after["noise_audit"],
        **base_after["val_summary"],
    }

    base_char_only = fit_and_calibrate_lr(
        train_78_df["text"].astype(str).tolist(),
        train_78_df["intent"].astype(str).tolist(),
        val_texts,
        val_intents,
        val_queues,
        use_char_ngrams=True,
        class_weight="balanced",
        use_oof_noise_defense=False,
        c_grid=(4.0, 6.0, 8.0),
    )
    ablations["ablation_char_only_no_oof_noise"] = {
        "best_C": base_char_only["best_C"],
        "val_in_scope_intent_acc": base_char_only["val_in_scope_intent_acc"],
        "calibration": base_char_only["calibration"],
        **base_char_only["val_summary"],
    }
    print(f"  Char-only:        cost=Rs {base_char_only['val_summary']['cost_per_1000']:.1f}, intent_acc={base_char_only['val_in_scope_intent_acc']}%, auto={base_char_only['val_summary']['auto_rate']*100:.2f}%, mis={base_char_only['val_summary']['misroute_rate']*100:.2f}%, fraud={base_char_only['val_summary']['f']}, oos={base_char_only['val_summary']['oos_auto']}", flush=True)
    print(f"  Char + OOF noise: cost=Rs {base_after['val_summary']['cost_per_1000']:.1f}, intent_acc={base_after['val_in_scope_intent_acc']}%, auto={base_after['val_summary']['auto_rate']*100:.2f}%, mis={base_after['val_summary']['misroute_rate']*100:.2f}%, fraud={base_after['val_summary']['f']}, oos={base_after['val_summary']['oos_auto']}", flush=True)

    chosen_after = base_after
    chosen_variant = "word_char_oof_noise_after"
    if (
        base_char_only["val_summary"]["cost_per_1000"] < base_after["val_summary"]["cost_per_1000"]
        and base_char_only["val_summary"]["f"] <= base_after["val_summary"]["f"]
    ):
        chosen_after = base_char_only
        chosen_variant = "word_char_after"
    ablations["chosen_stage4_baseline_variant"] = chosen_variant

    joblib.dump(
        {
            "vectorizer": chosen_after["vectorizer"],
            "classifier": chosen_after["classifier"],
            "classes": chosen_after["classes"],
            "intent_to_queue": load_intent_to_queue(),
            "temperature": chosen_after["operating_point"].temperature,
            "best_C": chosen_after["best_C"],
            "variant": chosen_variant,
        },
        MODELS_DIR / "baseline.joblib",
    )
    save_operating_point("baseline", chosen_after["operating_point"], chosen_after["val_summary"])
    set_default_model("baseline", "baseline_v1")

    pred_after_df = pd.DataFrame(
        {"id": val_ids, "queue": chosen_after["val_preds"], "confidence": np.round(chosen_after["val_confs"], 5)}
    )
    score_with_official_accept(
        SPLITS_DIR / "val.csv",
        pred_after_df,
        RESULTS_VAL_DIR / "baseline.csv",
        RESULTS_VAL_DIR / "baseline.json",
    )
    score_with_official_accept(
        SPLITS_DIR / "val.csv",
        pred_after_df,
        RESULTS_VAL_DIR / "baseline_after.csv",
        RESULTS_VAL_DIR / "baseline_after.json",
    )

    np.savez_compressed(
        RESULTS_VAL_DIR / "val_probs_baseline.npz",
        queue_probs=chosen_after["val_signals"]["queue_probs"],
        p_oos=chosen_after["val_signals"]["p_oos"],
        h_norm=chosen_after["val_signals"]["h_norm"],
        oov_ratios=chosen_after["val_oov_ratios"],
        class_probs=chosen_after["val_signals"]["class_probs"],
    )

    with (RESULTS_VAL_DIR / "ablations.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(ablations, f, indent=2)
        f.write("\n")

    plot_tradeoff_chart()
    print(f"\n[OK] Saved baseline artifacts, ablations.json, and tradeoff_chart.png (variant={chosen_variant}).", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TF-IDF + LR classical baseline & ablations")
    parser.add_argument("--plot-tradeoff", action="store_true", help="Regenerate trade-off chart only (D5)")
    args = parser.parse_args()

    if args.plot_tradeoff:
        plot_tradeoff_chart()
    else:
        run_training_and_ablations()


if __name__ == "__main__":
    main()
