"""Role 1 & Role 4: Evaluation Wrapper for Field Samples & Freeze-Day Official Test.

Aligned with unmodified client/accept.py and tools/pm_review.py naming rules:
  - Validation results:  results/val/{keyword,baseline_before,baseline,baseline_after,neural}.{csv,json}
  - Field Sample A:      results/field/a_{keyword,baseline_before,baseline_after,neural}.{csv,json}
  - Field Sample B:      results/field/b_{keyword,baseline_before,baseline_after,neural}.{csv,json}
                         (ONLY run once real human-written data/field_b.csv is collected!)
  - Official Frozen Test (Thu 10 Dec v1-freeze ONLY):
                         python -m src.evaluate --run-frozen-test --confirm-freeze
                         Refuses dirty git trees; invokes unmodified `python client/accept.py test`
                         once per system (`keyword`, `baseline`, `neural`) and plots
                         results/final/cost_breakdown.png.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.predict import TriagePredictor

ROOT = Path(__file__).resolve().parents[1]
CLIENT_DIR = ROOT / "client"
DATA_DIR = ROOT / "data"
RESULTS_VAL_DIR = ROOT / "results" / "val"
RESULTS_FIELD_DIR = ROOT / "results" / "field"
RESULTS_FINAL_DIR = ROOT / "results" / "final"


def run_batch_and_score(model_key: str, gold_csv: Path, pred_csv: Path, json_out: Path) -> Dict[str, Any]:
    df = pd.read_csv(gold_csv)
    predictor = TriagePredictor(model_name=model_key)
    preds_df = predictor.predict_batch(df)
    pred_csv.parent.mkdir(parents=True, exist_ok=True)
    preds_df.to_csv(pred_csv, index=False, lineterminator="\n")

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
            str(json_out),
        ],
        cwd=ROOT,
        check=True,
    )
    with json_out.open("r", encoding="utf-8") as f:
        return json.load(f)


def run_field_a() -> Dict[str, Any]:
    RESULTS_FIELD_DIR.mkdir(parents=True, exist_ok=True)
    field_a = DATA_DIR / "field_a.csv"
    jobs = [
        ("keyword", RESULTS_FIELD_DIR / "a_keyword.csv", RESULTS_FIELD_DIR / "a_keyword.json"),
        ("baseline_before", RESULTS_FIELD_DIR / "a_baseline_before.csv", RESULTS_FIELD_DIR / "a_baseline_before.json"),
        ("baseline", RESULTS_FIELD_DIR / "a_baseline_after.csv", RESULTS_FIELD_DIR / "a_baseline_after.json"),
        ("neural", RESULTS_FIELD_DIR / "a_neural.csv", RESULTS_FIELD_DIR / "a_neural.json"),
    ]
    out: Dict[str, Any] = {}
    for model_key, pred_csv, out_json in jobs:
        print(f"\n--- Field Sample A: {out_json.stem} ---")
        out[out_json.stem] = run_batch_and_score(model_key, field_a, pred_csv, out_json)
    return out


def run_field_b() -> Dict[str, Any]:
    field_b = DATA_DIR / "field_b.csv"
    if not field_b.exists():
        print(
            "\n[SKIP] data/field_b.csv does not exist yet.\n"
            "  Collect 40 real messages from people outside the team into data/field_b.csv\n"
            "  (using data/field_b_template.csv: columns id,text,label_1,label_2,queue with\n"
            "  labels in the 7 queues or OUT_OF_SCOPE), then re-run:\n"
            "    python -m src.evaluate --field-b"
        )
        return {}

    print("\n--- Field Sample B Inter-Annotator Agreement (client/accept.py agree) ---")
    subprocess.run(
        [sys.executable, str(CLIENT_DIR / "accept.py"), "agree", "--file", str(field_b)],
        cwd=ROOT,
        check=True,
    )

    RESULTS_FIELD_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("keyword", RESULTS_FIELD_DIR / "b_keyword.csv", RESULTS_FIELD_DIR / "b_keyword.json"),
        ("baseline_before", RESULTS_FIELD_DIR / "b_baseline_before.csv", RESULTS_FIELD_DIR / "b_baseline_before.json"),
        ("baseline", RESULTS_FIELD_DIR / "b_baseline_after.csv", RESULTS_FIELD_DIR / "b_baseline_after.json"),
        ("neural", RESULTS_FIELD_DIR / "b_neural.csv", RESULTS_FIELD_DIR / "b_neural.json"),
    ]
    out: Dict[str, Any] = {}
    for model_key, pred_csv, out_json in jobs:
        print(f"\n--- Field Sample B: {out_json.stem} ---")
        out[out_json.stem] = run_batch_and_score(model_key, field_b, pred_csv, out_json)
    return out


def generate_val_comparison_md() -> Path:
    entries: List[tuple[str, Path]] = [
        ("System 1: Bank Keyword Router (`client/keyword_rules.csv`)", RESULTS_VAL_DIR / "keyword.json"),
        ("System 2a: Classical Baseline (Stage 2 Word-Only, Before)", RESULTS_VAL_DIR / "baseline_before.json"),
        ("System 2b: Classical Baseline (Stage 4 Word+Char+OOF, After)", RESULTS_VAL_DIR / "baseline.json"),
        ("System 3: PyTorch Neural (`TriageEmbeddingBag`)", RESULTS_VAL_DIR / "neural.json"),
    ]

    lines = [
        "# Validation Model Comparison (n = 2,101: 2,001 Banking77 + 100 CLINC150 OUT_OF_SCOPE)",
        "",
        "> Scored by unmodified `client/accept.py score` strictly on `data/splits/val.csv`. Frozen test is sealed until Thursday 10 Dec (`v1-freeze`).",
        "",
        "| System | Fraud Misrouted | OOS Auto-Routed | Misroutes (Auto) | Auto-Routed | Cost / 1,000 (Rs) | Val Guide |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for label, path in entries:
        if not path.exists():
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        auto = d["auto"]
        mis_rate = (d["mis"] / auto * 100.0) if auto else 0.0
        auto_rate = d["auto"] / d["n"] * 100.0
        verdict = "ALL PASS" if d["all_terms_pass"] else "FAIL"
        lines.append(
            f"| {label} | {d['fraud_missed']} / {d['fraud']} "
            f"| {d['oos_auto']} / {d['oos']} "
            f"| {d['mis']} / {auto} ({mis_rate:.1f}%) "
            f"| {auto} / {d['n']} ({auto_rate:.1f}%) "
            f"| Rs {d['cost']:,.0f} | **{verdict}** |"
        )

    out_path = RESULTS_VAL_DIR / "model_comparison.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {out_path}")
    return out_path


def plot_cost_breakdown(final_results: Dict[str, Dict[str, Any]], out_path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def parts(d: Dict[str, Any]) -> tuple[float, float, float]:
        n = d["n"]
        return (d["humans"] * 12.0 / n * 1000.0, d["mis"] * 40.0 / n * 1000.0, d["fraud_missed"] * 2000.0 / n * 1000.0)

    labels = ["All-Human\nBaseline", "System 1:\nKeyword Router", "System 2:\nClassical Baseline", "System 3:\nPyTorch Neural"]
    p_kw = parts(final_results["keyword"])
    p_base = parts(final_results["baseline"])
    p_neu = parts(final_results["neural"])
    human_costs = [12000.0, p_kw[0], p_base[0], p_neu[0]]
    mis_costs = [0.0, p_kw[1], p_base[1], p_neu[1]]
    fraud_costs = [0.0, p_kw[2], p_base[2], p_neu[2]]
    totals = [h + m + f for h, m, f in zip(human_costs, mis_costs, fraud_costs)]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)
    fig.suptitle("Frozen Test (n = 3,380) — Cost per 1,000 Messages & Weekly Bank Economics (~40,000 msgs/wk)", fontsize=12.5, fontweight="bold")

    x = np.arange(len(labels))
    ax = axes[0]
    ax.bar(x, human_costs, 0.55, label="Human Deferral (Rs 12/msg)", color="#5c6bc0")
    ax.bar(x, mis_costs, 0.55, bottom=human_costs, label="Auto-Route Misroute (Rs 40/msg)", color="#ffa726")
    ax.bar(x, fraud_costs, 0.55, bottom=np.array(human_costs) + np.array(mis_costs), label="Fraud Penalty (Rs 2,000/miss)", color="#e53935")
    ax.axhline(12000.0, color="#212121", linestyle="--", linewidth=1.3, label="Bank Ceiling (Rs 12,000)")
    for i, tot in enumerate(totals):
        ax.text(i, tot + max(totals) * 0.02, f"Rs {tot:,.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Cost per 1,000 Messages (Rs)")
    ax.set_title("All Systems (Full Scale)")
    ax.set_ylim(0, max(totals) * 1.15)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    ax2 = axes[1]
    z_idx = [0, 2, 3]
    zx = np.arange(len(z_idx))
    zh, zm, zf = [human_costs[i] for i in z_idx], [mis_costs[i] for i in z_idx], [fraud_costs[i] for i in z_idx]
    zt = [totals[i] for i in z_idx]
    ax2.bar(zx, zh, 0.5, color="#5c6bc0")
    ax2.bar(zx, zm, 0.5, bottom=zh, color="#ffa726")
    ax2.bar(zx, zf, 0.5, bottom=np.array(zh) + np.array(zm), color="#e53935")
    ax2.axhline(12000.0, color="#212121", linestyle="--", linewidth=1.3)
    for i, tot in enumerate(zt):
        note = f"Rs {tot:,.0f}\n(Saves Rs {(12000.0 - tot) * 40.0:,.0f}/wk)" if i > 0 else f"Rs {tot:,.0f}\n(Baseline)"
        ax2.text(i, tot + 350, note, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(zx)
    ax2.set_xticklabels([labels[i] for i in z_idx], fontsize=9)
    ax2.set_ylabel("Cost per 1,000 Messages (Rs)")
    ax2.set_title("Zoom: All-Human vs. ML Systems")
    ax2.set_ylim(0, 14500)
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Saved frozen-test cost breakdown chart to {out_path}")
    return out_path


def run_single_shot_frozen_test(confirm_freeze: bool) -> Dict[str, Dict[str, Any]]:
    """Run ONCE per system at Thursday v1-freeze on a clean committed tree."""
    if not confirm_freeze:
        sys.exit(
            "STOP: Frozen test is sealed until Thursday 10 Dec (v1-freeze).\n"
            "Ensure all code, models, and configs are committed cleanly, then run:\n"
            "  python -m src.evaluate --run-frozen-test --confirm-freeze"
        )

    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if dirty:
        sys.exit(
            "STOP: Refusing to run frozen test on a dirty working tree!\n"
            "Commit all changes outside results/ first so results/test_runs.log records tree=clean:\n"
            f"{dirty}"
        )

    RESULTS_FINAL_DIR.mkdir(parents=True, exist_ok=True)
    frozen_df = pd.read_csv(DATA_DIR / "frozen_test.csv")
    results: Dict[str, Dict[str, Any]] = {}

    for name in ("keyword", "baseline", "neural"):
        pred_csv = RESULTS_FINAL_DIR / f"{name}.csv"
        predictor = TriagePredictor(model_name=name)
        predictor.predict_batch(frozen_df).to_csv(pred_csv, index=False, lineterminator="\n")
        subprocess.run(
            [sys.executable, str(CLIENT_DIR / "accept.py"), "test", "--pred", str(pred_csv), "--name", name],
            cwd=ROOT,
            check=True,
        )
        results[name] = json.loads((RESULTS_FINAL_DIR / f"{name}.json").read_text(encoding="utf-8"))

    plot_cost_breakdown(results, RESULTS_FINAL_DIR / "cost_breakdown.png")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Field evaluation & freeze-day official test runner")
    parser.add_argument("--field-a", action="store_true", help="Score Field Sample A (360 CLINC150 msgs)")
    parser.add_argument("--field-b", action="store_true", help="Score real human Field Sample B if present")
    parser.add_argument("--field", action="store_true", help="Score Field Sample A (and Field Sample B if present)")
    parser.add_argument("--val-table", action="store_true", help="Write results/val/model_comparison.md")
    parser.add_argument("--run-frozen-test", action="store_true", help="Freeze-day official test runner (Thu 10 Dec ONLY)")
    parser.add_argument("--confirm-freeze", action="store_true", help="Required guard confirming clean freeze-day run")
    args = parser.parse_args()

    if args.field or args.field_a:
        run_field_a()
    if args.field or args.field_b:
        run_field_b()
    if args.val_table:
        generate_val_comparison_md()
    if args.run_frozen_test:
        run_single_shot_frozen_test(confirm_freeze=args.confirm_freeze)
    if not (args.field or args.field_a or args.field_b or args.val_table or args.run_frozen_test):
        parser.print_help()


if __name__ == "__main__":
    main()
