"""
Two-Point Upper-Tail POT Calibration (TP-POT & ST-POT).

Strictly distribution-free, label-free score calibration for heterogeneous
multi-detector ensembles (Proposition 2.1 & Theorem 2.2).
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, Mapping, Sequence, Union

import numpy as np


def tp_pot_calibrate(
    raw: np.ndarray,
    tr_len: int,
    q_u: float = 95.0,
    q_hi: float = 99.5,
    knee: float = 6.0,
) -> np.ndarray:
    """Strictly causal two-point upper-tail POT calibration (zero test statistics).

    Anchors each score stream directly at its prefix upper-tail quantiles
    (u = Q_{q_u,tr} -> 1.0, q_hi = Q_{q_hi,tr} -> 1 + knee * asinh(1 / knee))
    with smooth unbounded asinh continuation above u.
    """
    x = np.nan_to_num(np.asarray(raw, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    tr = max(2, min(int(tr_len), len(x)))
    x_tr = x[:tr]
    q25, q50, q75, u, qhi = np.percentile(x_tr, [25.0, 50.0, 75.0, q_u, q_hi])
    iqr = max((q75 - q25) / 1.349, 0.2 * float(np.std(x_tr)), 1e-5)
    span = max(u - q50, iqr)
    sig_pot = max(qhi - u, 0.005 * span, 1e-5)
    z_body = np.clip((x - q50) / span, -0.5, 1.0)
    z_pot = knee * np.arcsinh(np.maximum(0.0, x - u) / (knee * sig_pot))
    return (z_body + z_pot).astype(np.float64)


def fuse_consensus_peak(
    z_streams: Union[Sequence[np.ndarray], np.ndarray],
    weights: Sequence[float] | None = None,
    w_max: float = 0.50,
) -> np.ndarray:
    """Consensus-peak fusion: (1 - w_max) * weighted_mean(Z) + w_max * max(Z)."""
    Z = np.stack([np.asarray(z, dtype=np.float64).ravel() for z in z_streams], axis=0)
    if weights is None:
        z_mean = Z.mean(axis=0)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / (float(w.sum()) + 1e-8)
        z_mean = (Z * w[:, None]).sum(axis=0)
    z_max = Z.max(axis=0)
    return ((1.0 - w_max) * z_mean + w_max * z_max).astype(np.float64)


def st_pot_calibrate_and_fuse(
    axes_dict: Mapping[str, np.ndarray],
    tr_len: int,
    q_u: float = 95.0,
    q_hi: float = 99.5,
    drift_tau: float = 2.0,
    knee: float = 6.0,
    w_max: float = 0.50,
    causal_only: bool = False,
    use_trust: bool = True,
) -> np.ndarray:
    """Calibrate and fuse a dictionary of heterogeneous raw detector score streams.

    Args:
        axes_dict: Mapping from detector name -> 1D raw score array of length T.
        tr_len: Prefix length T_tr (nominally normal training prefix).
        q_u: Lower POT pinning percentile (default 95.0).
        q_hi: Upper POT pinning percentile (default 99.5).
        drift_tau: Stationarity trust decay scale tau (default 2.0).
        knee: Smooth asinh continuation knee kappa (default 6.0).
        w_max: Consensus-peak fusion weight on pointwise max (default 0.50).
        causal_only: If True, run strictly causal TP-POT (zero test statistics).
        use_trust: If False (and causal_only=False), run TP-POT + Batch Bulk Guard only.
    """
    zs, trusts = [], []
    for raw in axes_dict.values():
        x = np.nan_to_num(np.asarray(raw, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0).copy()
        tr = max(2, min(int(tr_len), len(x)))
        x_tr = x[:tr]
        has_test = (not causal_only) and (tr < len(x) - 10)
        x_te = x[tr:] if has_test else x
        q25, q50, q75, q80, u, qhi = np.percentile(x_tr, [25.0, 50.0, 75.0, 80.0, q_u, q_hi])
        iqr = max((q75 - q25) / 1.349, 0.2 * float(np.std(x_tr)), 1e-5)
        span = max(u - q50, iqr)

        if has_test:
            q25_te = float(np.percentile(x_te, 25.0))
            q50_te = float(np.percentile(x_te, 50.0))
            if use_trust:
                drift = 0.5 * (max(0.0, q50_te - q50) + max(0.0, q25_te - q25)) / span
                trust = 0.15 + 0.85 * float(math.exp(-drift / drift_tau))
            else:
                trust = 1.0
            if (q25_te - q25) > 0.3 * iqr:
                x[tr:] = x[tr:] - (q25_te - q25)
            q50_a, q80_a = np.percentile(x[tr:], [50.0, 80.0])
            dbulk = max(0.0, (q80_a - q50_a) - (q80 - q50))
        else:
            dbulk, trust = 0.0, 1.0

        sig = max(qhi - u, 0.5 * dbulk, 0.005 * span, 1e-5)
        z_body = np.clip((x - q50) / span, -0.5, 1.0)
        z_pot = knee * np.arcsinh(np.maximum(0.0, x - u) / (knee * sig))
        zs.append((z_body + z_pot) * trust)
        trusts.append(trust)

    return fuse_consensus_peak(zs, weights=trusts, w_max=w_max).astype(np.float32)


def naive_body_calibrate(raw: np.ndarray, tr_len: int) -> np.ndarray:
    """Canonical body-scaling baseline: asinh((x - q50) / iqr)."""
    x = np.nan_to_num(np.asarray(raw, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    x_tr = x[: max(2, min(int(tr_len), len(x)))]
    q25, q50, q75 = np.percentile(x_tr, [25.0, 50.0, 75.0])
    iqr = max((q75 - q25) / 1.349, 0.2 * float(np.std(x_tr)), 1e-5)
    return np.arcsinh((x - q50) / iqr)


def rank_norm_calibrate(raw: np.ndarray, tr_len: int) -> np.ndarray:
    """Prefix empirical-CDF rank baseline (saturates above prefix maximum)."""
    x = np.nan_to_num(np.asarray(raw, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    x_tr = np.sort(x[: max(2, min(int(tr_len), len(x)))])
    return np.searchsorted(x_tr, x, side="right") / float(len(x_tr) + 1)
