#!/usr/bin/env python3
"""Evaluate TP-POT plug-in calibration on the Numenta Anomaly Benchmark (NAB).

Compares strictly causal TP-POT against RankNorm and Naive-Body on a heterogeneous
5-detector pool (IForest, PCA, kNN, LOF, Diff1) across labeled NAB streams.

Usage:
    python3 scripts/evaluate_nab.py \
        --nab-root /path/to/NAB \
        --output runs/nab_eval.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

from tppot import (
    naive_body_calibrate,
    rank_norm_calibrate,
    st_pot_calibrate_and_fuse,
)


def compute_primary_metric(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_bin = (np.asarray(y_true).ravel() > 0).astype(np.int32)
    sc = np.nan_to_num(np.asarray(scores, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    try:
        from TSB_AD.evaluation.metrics import get_metrics  # type: ignore

        return float(get_metrics(sc, y_bin)["VUS-PR"])
    except ImportError:
        return float(average_precision_score(y_bin, sc))


def build_windows(x: np.ndarray, w: int = 32) -> np.ndarray:
    pad = np.pad(x, (w - 1, 0), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(pad, w).copy()


def run_heterogeneous_pool(x: np.ndarray, t_tr: int) -> Dict[str, np.ndarray]:
    W = build_windows(x, w=32)
    mu = W[:t_tr].mean(axis=0, keepdims=True)
    sd = np.maximum(W[:t_tr].std(axis=0, keepdims=True), 1e-6)
    Wn = np.clip((W - mu) / sd, -10.0, 10.0)

    iforest = IsolationForest(n_estimators=100, random_state=2024).fit(Wn[:t_tr])
    s_if = -iforest.decision_function(Wn)

    n_comp = min(5, Wn.shape[1], max(1, t_tr - 1))
    pca = PCA(n_components=n_comp, random_state=2024).fit(Wn[:t_tr])
    rec = pca.inverse_transform(pca.transform(Wn))
    s_pca = np.mean((Wn - rec) ** 2, axis=1)

    k = min(5, max(1, t_tr - 1))
    nn = NearestNeighbors(n_neighbors=k).fit(Wn[:t_tr])
    dists, _ = nn.kneighbors(Wn)
    s_knn = dists.mean(axis=1)

    lof = LocalOutlierFactor(n_neighbors=min(20, max(2, t_tr - 1)), novelty=True).fit(Wn[:t_tr])
    s_lof = -lof.decision_function(Wn)

    s_diff = np.abs(np.diff(x, prepend=x[0]))
    return {"IForest": s_if, "PCA": s_pca, "kNN": s_knn, "LOF": s_lof, "Diff1": s_diff}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TP-POT plug-in calibration on Numenta NAB.")
    parser.add_argument("--nab-root", required=True, help="Root of cloned numenta/NAB repository.")
    parser.add_argument("--output", default="", help="Optional path to save JSON summary.")
    args = parser.parse_args()

    root = Path(args.nab_root)
    labels_path = root / "labels" / "combined_windows.json"
    if not labels_path.exists():
        raise FileNotFoundError(f"Expected NAB labels at {labels_path}")
    windows_map: Dict[str, List[List[str]]] = json.loads(labels_path.read_text())

    scores_by_method: Dict[str, List[float]] = {"RankNorm": [], "NaiveBody": [], "TP_POT": []}
    t0 = time.perf_counter()
    n_eval = 0
    for rel_path, win_list in sorted(windows_map.items()):
        if not win_list:
            continue
        csv_path = root / "data" / rel_path
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        ts = pd.to_datetime(df["timestamp"])
        vals = df["value"].to_numpy(dtype=np.float64)
        y = np.zeros(len(vals), dtype=np.int32)
        for start_s, end_s in win_list:
            mask = (ts >= pd.to_datetime(start_s)) & (ts <= pd.to_datetime(end_s))
            y[mask.to_numpy()] = 1
        t_tr = max(64, int(0.15 * len(vals)))
        if y[t_tr:].sum() == 0:
            continue

        pool = run_heterogeneous_pool(vals, t_tr)
        s_rank = np.mean([rank_norm_calibrate(r, t_tr) for r in pool.values()], axis=0)
        s_nb = np.mean([naive_body_calibrate(r, t_tr) for r in pool.values()], axis=0)
        s_tppot = st_pot_calibrate_and_fuse(pool, t_tr, causal_only=True)

        for name, sc in [("RankNorm", s_rank), ("NaiveBody", s_nb), ("TP_POT", s_tppot)]:
            scores_by_method[name].append(compute_primary_metric(y[t_tr:], sc[t_tr:]))
        n_eval += 1

    summary = {
        "n_streams": n_eval,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "mean_score": {k: round(float(np.mean(v)), 4) for k, v in scores_by_method.items()},
    }
    print(json.dumps(summary, indent=2))
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
