"""Role 2: Post-Hoc Calibration, Operating-Point Optimization & Chart Engine.

Aligned with unmodified client/accept.py (queues + OUT_OF_SCOPE + HUMAN).

Implements:
  1. Temperature Scaling (scalar T > 0 minimizing Validation NLL + ECE audit).
  2. Hierarchical 77-to-7 Probability Marginalization + Normalized 77-Intent
     Shannon Entropy H_norm(p_77) (Larson et al., 2019 + Banking77 structural bias fix).
  3. 4-Stage Guardrailed Bayes-Risk Decision Cascade:
       Stage 1: Input & Lexical Guardrail (empty/nonsense/OOV -> HUMAN)
       Stage 2: OOS & Uncertainty Gate (p_oos > tau_oos OR H_norm > tau_H -> HUMAN)
       Stage 3: Asymmetric Fraud Gate (p_FRAUD >= tau_fraud_route -> FRAUD;
                p_FRAUD >= tau_fraud_veto -> HUMAN priority fraud review)
       Stage 4: Non-Fraud Queue Gate (p_{q*} >= tau_main AND E[Cost(q*)] < 12 -> q*)
  4. Constrained Pareto/Grid Operating-Point Search strictly on Validation.
  5. One-Command Trade-Off Chart Regeneration (`python -m src.calibration --plot-tradeoff`).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLIENT_DIR = ROOT / "client"
CONFIGS_DIR = ROOT / "configs"
RESULTS_VAL_DIR = ROOT / "results" / "val"
OPERATING_POINT_PATH = CONFIGS_DIR / "operating_point.json"

QUEUE_ORDER: List[str] = [
    "ACCOUNT",
    "CARDS",
    "CASH",
    "CHARGES",
    "FRAUD",
    "TOPUPS",
    "TRANSFERS",
]
QUEUE_TO_IDX: Dict[str, int] = {q: i for i, q in enumerate(QUEUE_ORDER)}
FRAUD_IDX: int = QUEUE_TO_IDX["FRAUD"]
OOS_LABEL = "OUT_OF_SCOPE"
OOS_ALIASES = {"oos", "out_of_scope"}

COST_HUMAN = 12.0
COST_MISROUTE = 40.0
COST_FRAUD_PENALTY = 2000.0

HIGH_RISK_FRAUD_REGEX = re.compile(
    r"\b(stolen|fraud|fraudulent|compromised|unauthorised|unauthorized|hacked|scam|skimmed|"
    r"snatched|phishing|not\s+recogni[sz]e|don'?t\s+recogni[sz]e|didn'?t\s+make|"
    r"did\s+not\s+make|never\s+made|someone\s+else\s+used|lost\s+my\s+card|lost\s+card|"
    r"lost\s+my\s+phone|without\s+my\s+permission|leaked)\b",
    flags=re.IGNORECASE,
)


@dataclass
class OperatingPoint:
    temperature: float = 1.0
    tau_main: float = 0.75
    tau_fraud_veto: float = 0.006
    tau_fraud_route: float = 0.65
    tau_H: float = 0.50
    tau_oos: float = 0.10
    enforce_bayes_cost: bool = True
    enable_lexical_fraud_veto: bool = True
    lexical_fraud_margin: float = 0.88


def is_oos_label(label: str) -> bool:
    return str(label).strip().lower() in OOS_ALIASES


def load_intent_to_queue() -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    with (CLIENT_DIR / "intent_to_queue.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            mapping[str(row["intent"])] = str(row["queue"])
    return mapping


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-4)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == y_true).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def fit_temperature(
    logits: np.ndarray,
    y_true: np.ndarray,
    bounds: Tuple[float, float] = (0.15, 5.0),
) -> Tuple[float, Dict[str, float]]:
    """Optimize scalar temperature T > 0 on Validation logits by minimizing NLL."""
    from scipy.optimize import minimize_scalar

    logits = np.asarray(logits, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    valid_mask = (y_true >= 0) & (y_true < logits.shape[1])
    z = logits[valid_mask]
    y = y_true[valid_mask]

    def nll(temp: float) -> float:
        p = softmax_np(z, temperature=temp)
        p_true = np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    nll_before = nll(1.0)
    ece_before = compute_ece(softmax_np(z, 1.0), y)
    res = minimize_scalar(nll, bounds=bounds, method="bounded")
    best_t = float(res.x)
    nll_after = nll(best_t)
    ece_after = compute_ece(softmax_np(z, best_t), y)

    stats = {
        "temperature": round(best_t, 5),
        "nll_before": round(nll_before, 5),
        "nll_after": round(nll_after, 5),
        "ece_before": round(ece_before, 5),
        "ece_after": round(ece_after, 5),
    }
    return best_t, stats


def build_marginalization_matrix(
    classes: Sequence[str],
    intent_to_queue: Dict[str, str],
) -> Tuple[np.ndarray, Optional[int], List[int]]:
    """Construct C x 7 matrix mapping class probabilities to 7 operational queues."""
    c_len = len(classes)
    mat = np.zeros((c_len, len(QUEUE_ORDER)), dtype=np.float64)
    oos_idx: Optional[int] = None
    in_scope_indices: List[int] = []

    for idx, cls_name in enumerate(classes):
        cls_str = str(cls_name)
        if is_oos_label(cls_str):
            oos_idx = idx
            continue
        if cls_str in QUEUE_TO_IDX:
            q_idx = QUEUE_TO_IDX[cls_str]
        elif cls_str in intent_to_queue:
            q_idx = QUEUE_TO_IDX[intent_to_queue[cls_str]]
        else:
            raise ValueError(f"Unknown class label '{cls_str}' during marginalization.")
        mat[idx, q_idx] = 1.0
        in_scope_indices.append(idx)

    return mat, oos_idx, in_scope_indices


def extract_signals(
    logits: np.ndarray,
    classes: Sequence[str],
    temperature: float,
    intent_to_queue: Optional[Dict[str, str]] = None,
) -> Dict[str, np.ndarray]:
    """Compute calibrated intent probs, marginalized 7-queue probs, p_oos, and H_norm."""
    i2q = intent_to_queue or load_intent_to_queue()
    mat, oos_idx, in_scope_idx = build_marginalization_matrix(classes, i2q)

    probs = softmax_np(logits, temperature=temperature)
    queue_probs = probs @ mat  # (N, 7)
    p_oos = probs[:, oos_idx].copy() if oos_idx is not None else np.zeros(len(probs), dtype=np.float64)

    p_in = probs[:, in_scope_idx]
    p_in_norm = p_in / np.clip(np.sum(p_in, axis=1, keepdims=True), 1e-12, None)
    denom = math.log(max(len(in_scope_idx), 2))
    h_norm = -np.sum(p_in_norm * np.log(np.clip(p_in_norm, 1e-12, 1.0)), axis=1) / denom
    h_norm = np.clip(h_norm, 0.0, 1.0)

    return {
        "class_probs": probs,
        "queue_probs": queue_probs,
        "p_oos": p_oos,
        "h_norm": h_norm,
    }


def input_guardrail_check(text: str, oov_ratio: float = 0.0) -> Optional[str]:
    """Stage 1 Input & Lexical Guardrail."""
    raw = "" if text is None else str(text)
    alpha_count = sum(1 for ch in raw if ch.isalpha())
    if not raw.strip() or alpha_count < 2:
        return "empty_or_invalid_input"
    if oov_ratio >= 1.0 - 1e-9:
        return "zero_vocab_overlap"
    return None


def has_high_risk_fraud_cue(text: str) -> bool:
    return bool(HIGH_RISK_FRAUD_REGEX.search("" if text is None else str(text)))


def route_batch(
    queue_probs: np.ndarray,
    p_oos: np.ndarray,
    h_norm: np.ndarray,
    op: OperatingPoint,
    texts: Optional[Sequence[str]] = None,
    oov_ratios: Optional[np.ndarray] = None,
) -> Tuple[List[str], np.ndarray, List[str]]:
    """Execute the 4-Stage Guardrailed Bayes-Risk Decision Cascade."""
    n = len(queue_probs)
    preds: List[str] = ["HUMAN"] * n
    confs = np.zeros(n, dtype=np.float64)
    reasons: List[str] = ["below_confidence_threshold"] * n

    p_fraud_arr = queue_probs[:, FRAUD_IDX]
    top_q_idx = np.argmax(queue_probs, axis=1)
    top_q_prob = queue_probs[np.arange(n), top_q_idx]

    fraud_cues: Optional[List[bool]] = None
    if texts is not None and op.enable_lexical_fraud_veto:
        fraud_cues = [has_high_risk_fraud_cue(t) for t in texts]

    for i in range(n):
        if texts is not None:
            oov_r = float(oov_ratios[i]) if oov_ratios is not None else 0.0
            g_reason = input_guardrail_check(texts[i], oov_ratio=oov_r)
            if g_reason is not None:
                preds[i] = "HUMAN"
                confs[i] = 0.0
                reasons[i] = g_reason
                continue

        pf = float(p_fraud_arr[i])
        po = float(p_oos[i])
        hn = float(h_norm[i])
        qi = int(top_q_idx[i])
        pq = float(top_q_prob[i])

        # Stage 2: OOS & Uncertainty Gate
        if po > op.tau_oos or hn > op.tau_H:
            if pf >= op.tau_fraud_route and po <= max(op.tau_oos, 0.35):
                preds[i] = "FRAUD"
                confs[i] = pf
                reasons[i] = "high_conf_fraud"
            else:
                preds[i] = "HUMAN"
                confs[i] = pq
                reasons[i] = "oos_or_high_entropy"
            continue

        # Stage 3: Asymmetric Fraud Gate
        if pf >= op.tau_fraud_route:
            preds[i] = "FRAUD"
            confs[i] = pf
            reasons[i] = "high_conf_fraud"
            continue

        lexical_veto = fraud_cues is not None and fraud_cues[i] and (pq < op.lexical_fraud_margin)
        if pf >= op.tau_fraud_veto or lexical_veto:
            preds[i] = "HUMAN"
            confs[i] = pf if pf >= op.tau_fraud_veto else pq
            reasons[i] = "fraud_safety_veto"
            continue

        # Stage 4: Non-Fraud Queue Gate
        if qi == FRAUD_IDX:
            preds[i] = "HUMAN"
            confs[i] = pf
            reasons[i] = "fraud_safety_veto"
            continue

        expected_cost = COST_MISROUTE * (1.0 - pq) + COST_FRAUD_PENALTY * pf
        bayes_ok = (expected_cost < COST_HUMAN) if op.enforce_bayes_cost else True
        if pq >= op.tau_main and bayes_ok:
            preds[i] = QUEUE_ORDER[qi]
            confs[i] = pq
            reasons[i] = "high_conf_queue"
        else:
            preds[i] = "HUMAN"
            confs[i] = pq
            reasons[i] = "below_confidence_threshold"

    return preds, confs, reasons


def fast_eval_arrays(preds_idx: np.ndarray, gold_idx: np.ndarray) -> Dict[str, float]:
    """Vectorized evaluator matching client/accept.py cost & term definitions."""
    n = len(gold_idx)
    is_human = preds_idx == 8
    is_auto = ~is_human
    h = int(np.sum(is_human))
    auto = n - h
    m = int(np.sum(is_auto & (preds_idx != gold_idx)))
    n_fraud = int(np.sum(gold_idx == FRAUD_IDX))
    n_oos = int(np.sum(gold_idx == 7))
    f_missed = int(np.sum((gold_idx == FRAUD_IDX) & is_auto & (preds_idx != FRAUD_IDX)))
    oos_auto = int(np.sum((gold_idx == 7) & is_auto))

    misroute_rate = (m / auto) if auto > 0 else 0.0
    auto_rate = auto / n
    fraud_rate = (f_missed / n_fraud) if n_fraud > 0 else 0.0
    oos_rate = (oos_auto / n_oos) if n_oos > 0 else 0.0
    cost_1000 = ((COST_MISROUTE * m + COST_HUMAN * h + COST_FRAUD_PENALTY * f_missed) / n) * 1000.0
    return {
        "n": n,
        "h": h,
        "auto": auto,
        "m": m,
        "f": f_missed,
        "n_fraud": n_fraud,
        "oos_auto": oos_auto,
        "n_oos": n_oos,
        "misroute_rate": misroute_rate,
        "auto_rate": auto_rate,
        "fraud_rate": fraud_rate,
        "oos_rate": oos_rate,
        "cost_per_1000": cost_1000,
    }


def _vectorized_decide(
    queue_probs: np.ndarray,
    p_oos: np.ndarray,
    h_norm: np.ndarray,
    top_q_idx: np.ndarray,
    top_q_prob: np.ndarray,
    invalid_mask: np.ndarray,
    fraud_cue_mask: np.ndarray,
    tau_main: float,
    tau_fraud_veto: float,
    tau_fraud_route: float,
    tau_H: float,
    tau_oos: float,
    enforce_bayes_cost: bool = True,
    enable_lexical_fraud_veto: bool = True,
    lexical_fraud_margin: float = 0.88,
) -> np.ndarray:
    n = len(queue_probs)
    preds = np.full(n, 8, dtype=np.int8)
    pf = queue_probs[:, FRAUD_IDX]

    valid = ~invalid_mask
    oos_or_uncertain = (p_oos > tau_oos) | (h_norm > tau_H)

    route_fraud = valid & (pf >= tau_fraud_route) & ((~oos_or_uncertain) | (p_oos <= max(tau_oos, 0.35)))
    preds[route_fraud] = FRAUD_IDX

    rem = valid & (~oos_or_uncertain) & (~route_fraud)
    veto = pf >= tau_fraud_veto
    if enable_lexical_fraud_veto:
        veto = veto | (fraud_cue_mask & (top_q_prob < lexical_fraud_margin))

    cand = rem & (~veto) & (top_q_idx != FRAUD_IDX) & (top_q_prob >= tau_main)
    if enforce_bayes_cost:
        exp_cost = COST_MISROUTE * (1.0 - top_q_prob) + COST_FRAUD_PENALTY * pf
        cand = cand & (exp_cost < COST_HUMAN)

    preds[cand] = top_q_idx[cand]
    return preds


def _encode_gold_queues(gold_queues: Sequence[str]) -> np.ndarray:
    gold_map = {**QUEUE_TO_IDX, OOS_LABEL: 7, "OOS": 7}
    return np.array([gold_map[str(q)] for q in gold_queues], dtype=np.int8)


def optimize_operating_point(
    queue_probs: np.ndarray,
    p_oos: np.ndarray,
    h_norm: np.ndarray,
    gold_queues: Sequence[str],
    temperature: float,
    texts: Optional[Sequence[str]] = None,
    oov_ratios: Optional[np.ndarray] = None,
    enforce_bayes_cost: bool = True,
    enable_lexical_fraud_veto: bool = True,
    single_threshold_only: bool = False,
) -> Tuple[OperatingPoint, Dict[str, Any]]:
    """Constrained Pareto/grid search strictly on Validation with safety buffers."""
    gold_idx = _encode_gold_queues(gold_queues)
    top_q_idx = np.argmax(queue_probs, axis=1).astype(np.int8)
    top_q_prob = queue_probs[np.arange(len(queue_probs)), top_q_idx]

    invalid_mask = np.zeros(len(gold_idx), dtype=bool)
    fraud_cue_mask = np.zeros(len(gold_idx), dtype=bool)
    if texts is not None:
        for i, t in enumerate(texts):
            oov_r = float(oov_ratios[i]) if oov_ratios is not None else 0.0
            if input_guardrail_check(t, oov_r) is not None:
                invalid_mask[i] = True
            if has_high_risk_fraud_cue(t):
                fraud_cue_mask[i] = True

    if single_threshold_only:
        best_op = None
        best_metrics = None
        best_score = float("inf")
        for tau in np.linspace(0.35, 0.96, 62):
            preds = _vectorized_decide(
                queue_probs,
                p_oos,
                h_norm,
                top_q_idx,
                top_q_prob,
                invalid_mask,
                fraud_cue_mask,
                tau_main=float(tau),
                tau_fraud_veto=1.01,
                tau_fraud_route=float(tau),
                tau_H=1.01,
                tau_oos=1.01,
                enforce_bayes_cost=False,
                enable_lexical_fraud_veto=False,
            )
            m = fast_eval_arrays(preds, gold_idx)
            penalty = (
                max(0.0, m["fraud_rate"] - (4.0 / 240.0)) * 5e5
                + max(0.0, m["oos_rate"] - 0.10) * 2e5
                + max(0.0, m["misroute_rate"] - 0.03) * 2e5
                + max(0.0, 0.70 - m["auto_rate"]) * 2e5
            )
            obj = m["cost_per_1000"] + penalty
            if obj < best_score:
                best_score = obj
                best_metrics = m
                best_op = OperatingPoint(
                    temperature=round(temperature, 5),
                    tau_main=round(float(tau), 4),
                    tau_fraud_veto=1.01,
                    tau_fraud_route=round(float(tau), 4),
                    tau_H=1.01,
                    tau_oos=1.01,
                    enforce_bayes_cost=False,
                    enable_lexical_fraud_veto=False,
                )
        assert best_op is not None and best_metrics is not None
        return best_op, {"tier": "single_threshold_ablation", **best_metrics}

    has_explicit_oos = bool(np.max(p_oos) > 1e-6)
    tau_main_grid = [0.55, 0.62, 0.68, 0.72, 0.75, 0.78, 0.80, 0.82, 0.85, 0.88]
    tau_fraud_veto_grid = [0.006, 0.01, 0.015, 0.025, 0.04, 0.06, 0.09, 0.14]
    tau_fraud_route_grid = [0.50, 0.58, 0.65, 0.72, 0.78]
    tau_H_grid = [0.35, 0.42, 0.48, 0.54, 0.60, 0.66, 0.74, 0.85, 1.01]
    tau_oos_grid = [0.04, 0.07, 0.10, 0.14, 0.18, 0.24, 0.32, 0.45] if has_explicit_oos else [1.01]

    tiers = [
        ("tier1_buffered", lambda m: m["f"] == 0 and m["oos_rate"] <= 0.05 and m["misroute_rate"] <= 0.022 and m["auto_rate"] >= 0.75 and m["cost_per_1000"] < 12000),
        ("tier2_moderate_buffer", lambda m: m["f"] <= 1 and m["oos_rate"] <= 0.07 and m["misroute_rate"] <= 0.026 and m["auto_rate"] >= 0.72 and m["cost_per_1000"] < 12000),
        ("tier3_exact_bank_terms", lambda m: m["fraud_rate"] <= (4.0 / 240.0) + 1e-12 and m["oos_rate"] <= 0.10 + 1e-12 and m["misroute_rate"] <= 0.03 + 1e-12 and m["auto_rate"] >= 0.70 - 1e-12 and m["cost_per_1000"] < 12000),
    ]

    best_by_tier: Dict[str, Tuple[float, OperatingPoint, Dict[str, Any]]] = {}
    fallback_best: Optional[Tuple[float, OperatingPoint, Dict[str, Any]]] = None

    for tau_oos in tau_oos_grid:
        for tau_H in tau_H_grid:
            oos_gate = (p_oos > tau_oos) | (h_norm > tau_H)
            if np.mean(~oos_gate) < 0.65:
                continue
            for tau_fv in tau_fraud_veto_grid:
                for tau_fr in tau_fraud_route_grid:
                    if tau_fr <= tau_fv:
                        continue
                    for tau_m in tau_main_grid:
                        preds = _vectorized_decide(
                            queue_probs,
                            p_oos,
                            h_norm,
                            top_q_idx,
                            top_q_prob,
                            invalid_mask,
                            fraud_cue_mask,
                            tau_main=tau_m,
                            tau_fraud_veto=tau_fv,
                            tau_fraud_route=tau_fr,
                            tau_H=tau_H,
                            tau_oos=tau_oos,
                            enforce_bayes_cost=enforce_bayes_cost,
                            enable_lexical_fraud_veto=enable_lexical_fraud_veto,
                        )
                        m = fast_eval_arrays(preds, gold_idx)
                        op = OperatingPoint(
                            temperature=round(temperature, 5),
                            tau_main=round(tau_m, 4),
                            tau_fraud_veto=round(tau_fv, 4),
                            tau_fraud_route=round(tau_fr, 4),
                            tau_H=round(tau_H, 4),
                            tau_oos=round(tau_oos, 4),
                            enforce_bayes_cost=enforce_bayes_cost,
                            enable_lexical_fraud_veto=enable_lexical_fraud_veto,
                        )
                        cost = m["cost_per_1000"]

                        for tier_name, check_fn in tiers:
                            if check_fn(m):
                                if tier_name not in best_by_tier or cost < best_by_tier[tier_name][0]:
                                    best_by_tier[tier_name] = (cost, op, {"tier": tier_name, **m})
                                break

                        penalty = (
                            max(0.0, m["fraud_rate"] - (4.0 / 240.0)) * 6e5
                            + max(0.0, m["oos_rate"] - 0.10) * 3e5
                            + max(0.0, m["misroute_rate"] - 0.03) * 3e5
                            + max(0.0, 0.70 - m["auto_rate"]) * 3e5
                        )
                        pen_obj = cost + penalty
                        if fallback_best is None or pen_obj < fallback_best[0]:
                            fallback_best = (pen_obj, op, {"tier": "tier4_fallback", **m})

    for tier_name, _ in tiers:
        if tier_name in best_by_tier:
            return best_by_tier[tier_name][1], best_by_tier[tier_name][2]

    assert fallback_best is not None
    return fallback_best[1], fallback_best[2]


def save_operating_point(
    model_key: str,
    op: OperatingPoint,
    metadata: Optional[Dict[str, Any]] = None,
    path: Path = OPERATING_POINT_PATH,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            cfg = json.load(f)
    else:
        cfg = {
            "description": "Validation-calibrated per-model operating-point thresholds and temperature scaling",
            "default_model": "baseline",
            "models": {},
        }

    entry = asdict(op)
    entry["main_confidence_threshold"] = op.tau_main
    if metadata:
        entry["val_summary"] = metadata
    cfg.setdefault("models", {})[model_key] = entry
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")


def set_default_model(model_key: str, model_version: str, path: Path = OPERATING_POINT_PATH) -> None:
    with path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["default_model"] = model_key
    cfg["model_version"] = model_version
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")


def load_operating_point(model_key: Optional[str] = None, path: Path = OPERATING_POINT_PATH) -> Tuple[str, OperatingPoint, str]:
    with path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    key = model_key or cfg.get("default_model", "baseline")
    entry = cfg["models"][key]
    op = OperatingPoint(
        temperature=float(entry["temperature"]),
        tau_main=float(entry["tau_main"]),
        tau_fraud_veto=float(entry["tau_fraud_veto"]),
        tau_fraud_route=float(entry["tau_fraud_route"]),
        tau_H=float(entry["tau_H"]),
        tau_oos=float(entry["tau_oos"]),
        enforce_bayes_cost=bool(entry.get("enforce_bayes_cost", True)),
        enable_lexical_fraud_veto=bool(entry.get("enable_lexical_fraud_veto", True)),
        lexical_fraud_margin=float(entry.get("lexical_fraud_margin", 0.88)),
    )
    version = str(cfg.get("model_version", f"{key}_val_locked"))
    return key, op, version


def plot_tradeoff_chart(
    val_csv: Path = ROOT / "data" / "splits" / "val.csv",
    config_path: Path = OPERATING_POINT_PATH,
    out_path: Path = RESULTS_VAL_DIR / "tradeoff_chart.png",
) -> Path:
    """One-command regeneration of results/val/tradeoff_chart.png (R4, D5)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    val_df = pd.read_csv(val_csv)
    gold_queues = val_df["queue"].astype(str).tolist()
    texts = val_df["text"].astype(str).tolist()
    gold_idx = _encode_gold_queues(gold_queues)

    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    series_specs = [
        ("baseline", "Classical Baseline (TF-IDF + LR)", RESULTS_VAL_DIR / "val_probs_baseline.npz", "#1f77b4"),
        ("neural", "PyTorch Neural (EmbeddingBag)", RESULTS_VAL_DIR / "val_probs_neural.npz", "#d62728"),
    ]

    thresholds = np.linspace(0.30, 0.97, 68)
    curves: Dict[str, Dict[str, Any]] = {}

    for key, label, npz_path, color in series_specs:
        if not npz_path.exists() or key not in cfg.get("models", {}):
            continue
        data = np.load(npz_path)
        qp = data["queue_probs"]
        po = data["p_oos"]
        hn = data["h_norm"]
        oov_r = data["oov_ratios"] if "oov_ratios" in data else np.zeros(len(qp))
        _, op, _ = load_operating_point(key, config_path)

        top_q_idx = np.argmax(qp, axis=1).astype(np.int8)
        top_q_prob = qp[np.arange(len(qp)), top_q_idx]
        invalid_mask = np.array(
            [input_guardrail_check(t, float(oov_r[i])) is not None for i, t in enumerate(texts)],
            dtype=bool,
        )
        fraud_cue_mask = np.array([has_high_risk_fraud_cue(t) for t in texts], dtype=bool)

        autos, misroutes, oos_rates, fraud_rates, costs = [], [], [], [], []
        for tau in thresholds:
            preds = _vectorized_decide(
                qp,
                po,
                hn,
                top_q_idx,
                top_q_prob,
                invalid_mask,
                fraud_cue_mask,
                tau_main=float(tau),
                tau_fraud_veto=op.tau_fraud_veto,
                tau_fraud_route=op.tau_fraud_route,
                tau_H=op.tau_H,
                tau_oos=op.tau_oos,
                enforce_bayes_cost=op.enforce_bayes_cost,
                enable_lexical_fraud_veto=op.enable_lexical_fraud_veto,
            )
            m = fast_eval_arrays(preds, gold_idx)
            autos.append(m["auto_rate"] * 100.0)
            misroutes.append(m["misroute_rate"] * 100.0)
            oos_rates.append(m["oos_rate"] * 100.0)
            fraud_rates.append(m["fraud_rate"] * 100.0)
            costs.append(m["cost_per_1000"])

        sel_preds = _vectorized_decide(
            qp,
            po,
            hn,
            top_q_idx,
            top_q_prob,
            invalid_mask,
            fraud_cue_mask,
            tau_main=op.tau_main,
            tau_fraud_veto=op.tau_fraud_veto,
            tau_fraud_route=op.tau_fraud_route,
            tau_H=op.tau_H,
            tau_oos=op.tau_oos,
            enforce_bayes_cost=op.enforce_bayes_cost,
            enable_lexical_fraud_veto=op.enable_lexical_fraud_veto,
        )
        sel_m = fast_eval_arrays(sel_preds, gold_idx)

        curves[key] = {
            "label": label,
            "color": color,
            "op": op,
            "auto": np.array(autos),
            "misroute": np.array(misroutes),
            "oos": np.array(oos_rates),
            "fraud": np.array(fraud_rates),
            "cost": np.array(costs),
            "sel": sel_m,
        }

    if not curves:
        raise FileNotFoundError(
            "No validation probability files found in results/val/. Train baseline/neural first."
        )

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=150)
    fig.suptitle(
        "Support Inbox Triage — Validation Threshold Trade-Off & Bayes-Risk Operating Points",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    ax = axes[0, 0]
    ax.axvspan(70, 100, ymin=0, ymax=0.35, color="#e8f5e9", alpha=0.55, label="Bank Feasible Zone (>=70% auto, <=3% misroute)")
    ax.axvline(70.0, color="#2e7d32", linestyle="--", linewidth=1.2)
    ax.axhline(3.0, color="#c62828", linestyle="--", linewidth=1.2)
    for key, c in curves.items():
        ax.plot(c["auto"], c["misroute"], color=c["color"], linewidth=2.2, label=c["label"])
        ax.scatter(
            c["sel"]["auto_rate"] * 100.0,
            c["sel"]["misroute_rate"] * 100.0,
            color=c["color"],
            edgecolors="black",
            s=95,
            zorder=5,
        )
        ax.annotate(
            f"{key}\n(auto={c['sel']['auto_rate']*100:.1f}%, err={c['sel']['misroute_rate']*100:.2f}%)",
            xy=(c["sel"]["auto_rate"] * 100.0, c["sel"]["misroute_rate"] * 100.0),
            xytext=(8, 8 if key == "baseline" else -26),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=c["color"],
        )
    ax.set_title("Automation Coverage vs. Misroute Rate")
    ax.set_xlabel("Messages Auto-Routed (%)")
    ax.set_ylabel("Misroutes Among Auto-Routed (%)")
    ax.set_xlim(45, 98)
    ax.set_ylim(0, max(8.5, max(float(np.max(c["misroute"])) for c in curves.values()) * 1.05))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[0, 1]
    ax.axhline(12000.0, color="#424242", linestyle="--", linewidth=1.4, label="All-Human Baseline (Rs 12,000)")
    for key, c in curves.items():
        ax.plot(thresholds, c["cost"], color=c["color"], linewidth=2.2, label=c["label"])
        ax.scatter(
            c["op"].tau_main,
            c["sel"]["cost_per_1000"],
            color=c["color"],
            edgecolors="black",
            s=95,
            zorder=5,
        )
        ax.annotate(
            f"{key}: Rs {c['sel']['cost_per_1000']:,.0f}\n(tau={c['op'].tau_main:.2f})",
            xy=(c["op"].tau_main, c["sel"]["cost_per_1000"]),
            xytext=(-70, 12 if key == "baseline" else -28),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=c["color"],
        )
    ax.set_title("Expected Cost per 1,000 Messages vs. Main Threshold")
    ax.set_xlabel("Main Queue Confidence Threshold (tau_main)")
    ax.set_ylabel("Cost per 1,000 Messages (Rs)")
    ax.set_ylim(0, max(14000, max(float(np.max(c["cost"])) for c in curves.values()) * 1.05))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    ax = axes[1, 0]
    ax.axhline(10.0, color="#c62828", linestyle="--", linewidth=1.4, label="Bank OOS Limit (<= 10.0%)")
    ax.axhline(5.0, color="#ef6c00", linestyle=":", linewidth=1.2, label="Validation Safety Buffer (<= 5.0%)")
    for key, c in curves.items():
        ax.plot(thresholds, c["oos"], color=c["color"], linewidth=2.2, label=f"{c['label']} (tau_H={c['op'].tau_H:.2f}, tau_oos={c['op'].tau_oos:.2f})")
        ax.scatter(
            c["op"].tau_main,
            c["sel"]["oos_rate"] * 100.0,
            color=c["color"],
            edgecolors="black",
            s=95,
            zorder=5,
        )
    ax.set_title("Out-of-Scope (OOS) Auto-Routed Rate (Multi-Signal Gate Active)")
    ax.set_xlabel("Main Queue Confidence Threshold (tau_main)")
    ax.set_ylabel("OOS Messages Auto-Routed (%)")
    ax.set_ylim(-0.5, max(16.0, max(float(np.max(c["oos"])) for c in curves.values()) * 1.15))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    ax = axes[1, 1]
    ax.axhline((4.0 / 240.0) * 100.0, color="#c62828", linestyle="--", linewidth=1.4, label="Bank Fraud Limit (<= 1.67%, 4/240)")
    for key, c in curves.items():
        ax.plot(thresholds, c["fraud"], color=c["color"], linewidth=2.2, label=f"{c['label']} (tau_veto={c['op'].tau_fraud_veto:.3f})")
        ax.scatter(
            c["op"].tau_main,
            c["sel"]["fraud_rate"] * 100.0,
            color=c["color"],
            edgecolors="black",
            s=95,
            zorder=5,
        )
        ax.annotate(
            f"{key}: {c['sel']['f']}/{c['sel']['n_fraud']} misses",
            xy=(c["op"].tau_main, c["sel"]["fraud_rate"] * 100.0),
            xytext=(-65, 10 if key == "baseline" else 22),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color=c["color"],
        )
    ax.set_title("Fraud Misrouted to Non-Fraud Queue (Asymmetric Fraud Veto Active)")
    ax.set_xlabel("Main Queue Confidence Threshold (tau_main)")
    ax.set_ylabel("Fraud Misrouted to Non-Fraud Queue (%)")
    ax.set_ylim(-0.2, max(4.0, max(float(np.max(c["fraud"])) for c in curves.values()) * 1.25))
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout(rect=[0, 0.01, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Regenerated trade-off chart at {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibration and trade-off chart engine")
    parser.add_argument("--plot-tradeoff", "--plot", action="store_true", dest="plot_tradeoff")
    parser.add_argument("--out", default=str(RESULTS_VAL_DIR / "tradeoff_chart.png"))
    args = parser.parse_args()

    if args.plot_tradeoff:
        plot_tradeoff_chart(out_path=Path(args.out))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
