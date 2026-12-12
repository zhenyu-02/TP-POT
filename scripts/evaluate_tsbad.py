#!/usr/bin/env python3
"""Evaluate TP-POT / PrismAD / NeuroPrism on TSB-AD CSV files.

Usage:
    python3 scripts/evaluate_tsbad.py \
        --data /path/to/TSB-AD-M \
        --method prismad \
        --output runs/tsbad_m_eval.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from tppot import score_neuroprism, score_prism_ad, score_tp_pot_causal


def compute_metrics(y_true: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    """Use official TSB-AD `get_metrics` when installed; otherwise scikit-learn AUC-PR / AUC-ROC."""
    y_bin = (np.asarray(y_true).ravel() > 0).astype(np.int32)
    sc = np.nan_to_num(np.asarray(scores, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    try:
        from TSB_AD.evaluation.metrics import get_metrics  # type: ignore

        res = get_metrics(sc, y_bin)
        return {k: float(res[k]) for k in ["VUS-PR", "VUS-ROC", "AUC-PR", "AUC-ROC", "Standard-F1"] if k in res}
    except ImportError:
        if len(np.unique(y_bin)) < 2:
            return {"AUC-PR": 0.0, "AUC-ROC": 0.5}
        return {
            "AUC-PR": float(average_precision_score(y_bin, sc)),
            "AUC-ROC": float(roc_auc_score(y_bin, sc)),
        }


def infer_train_split(filepath: str, n_rows: int) -> int:
    """Parse official TSB-AD filename prefix length `tr_<int>` or fall back to 25%."""
    name = os.path.basename(filepath)
    m = re.search(r"tr_(\d+)", name)
    if m:
        t_tr = int(m.group(1))
        if 16 <= t_tr < n_rows:
            return t_tr
    return max(32, min(n_rows // 2, int(0.25 * n_rows)))


def load_tsbad_csv(filepath: str):
    df = pd.read_csv(filepath).dropna()
    X = df.iloc[:, :-1].to_numpy(dtype=np.float64)
    y = df.iloc[:, -1].to_numpy(dtype=np.int32)
    t_tr = infer_train_split(filepath, len(X))
    return X, y, t_tr


def score_series(method: str, X: np.ndarray, t_tr: int, seed: int) -> np.ndarray:
    X_tr = X[:t_tr]
    if method == "tppot_causal":
        return score_tp_pot_causal(X_tr, X)
    if method == "prismad":
        return score_prism_ad(X_tr, X)
    if method == "neuroprism":
        return score_neuroprism(X_tr, X, seed=seed)
    raise ValueError(f"Unknown method: {method}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TP-POT / PrismAD / NeuroPrism on TSB-AD CSVs.")
    parser.add_argument("--data", required=True, help="Path to a TSB-AD CSV file or directory of CSVs.")
    parser.add_argument("--method", choices=["tppot_causal", "prismad", "neuroprism"], default="prismad")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--max-files", type=int, default=0, help="Optional cap for quick smoke tests (0 = all).")
    parser.add_argument("--output", default="", help="Optional path to save JSON summary.")
    args = parser.parse_args()

    p = Path(args.data)
    files: List[str] = [str(p)] if p.is_file() else sorted(glob.glob(str(p / "*.csv")))
    if args.max_files > 0:
        files = files[: args.max_files]
    if not files:
        raise FileNotFoundError(f"No CSV files found under {args.data}")

    per_file: List[Dict] = []
    t0 = time.perf_counter()
    for idx, fp in enumerate(files, 1):
        X, y, t_tr = load_tsbad_csv(fp)
        s0 = time.perf_counter()
        scores = score_series(args.method, X, t_tr, args.seed)
        elapsed = time.perf_counter() - s0
        m = compute_metrics(y[t_tr:], scores[t_tr:])
        rec = {
            "file": os.path.basename(fp),
            "T": int(len(X)),
            "C": int(X.shape[1]),
            "T_tr": int(t_tr),
            "elapsed_sec": round(elapsed, 4),
            **{k: round(float(v), 6) for k, v in m.items()},
        }
        per_file.append(rec)
        if idx % 20 == 0 or idx == len(files):
            key = "VUS-PR" if "VUS-PR" in rec else "AUC-PR"
            mean_val = float(np.mean([r[key] for r in per_file]))
            print(f"[{idx}/{len(files)}] running mean {key} = {mean_val:.4f}")

    total_sec = time.perf_counter() - t0
    metric_keys = [k for k in per_file[0] if k not in {"file", "T", "C", "T_tr", "elapsed_sec"}]
    summary = {
        "method": args.method,
        "seed": args.seed,
        "n_files": len(per_file),
        "total_sec": round(total_sec, 3),
        "mean_metrics": {k: round(float(np.mean([r[k] for r in per_file])), 6) for k in metric_keys},
        "per_file": per_file,
    }
    print(json.dumps(summary["mean_metrics"], indent=2))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
