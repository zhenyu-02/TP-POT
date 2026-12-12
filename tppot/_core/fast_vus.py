#!/usr/bin/env python3
from __future__ import annotations
"""
Bit-exact accelerated implementation of official TSB-AD RangeAUC_volume_opt (VUS-ROC & VUS-PR).
Exploits the exact algebraic fact that RangeAUC_volume_opt only reads `labels` and `pred`
inside the dilated anomaly intervals `l` (typically 1-5% of T), avoiding redundant
O(windowSize * thre * T) full-array copies and comparisons.

Unit-tested against TSB_AD.evaluation.basic_metrics.basic_metricor.RangeAUC_volume_opt
to < 1e-12 max absolute difference.
"""
import numpy as np
from TSB_AD.evaluation.basic_metrics import basic_metricor


def fast_vus_exact(labels_original: np.ndarray, score: np.ndarray, windowSize: int, thre: int = 250):
    labels_original = np.asarray(labels_original, dtype=int).ravel()
    score = np.asarray(score, dtype=np.float64).ravel()
    n = len(score)
    grader = basic_metricor()

    P = int(np.sum(labels_original))
    if P == 0:
        return 0.0, 0.0
    seq = grader.range_convers_new(labels_original)
    l_max = grader.new_sequence(labels_original, seq, windowSize)

    # Exact thresholds & N_pred identical to RangeAUC_volume_opt
    score_sorted = -np.sort(-score)
    idx_grid = np.linspace(0, n - 1, thre).astype(int)
    thresholds = score_sorted[idx_grid]  # descending, shape (thre,)

    # Fast exact N_pred via searchsorted on ascending sorted scores:
    # count(score >= t) = n - searchsorted(asc, t, side='left')
    score_asc = score_sorted[::-1]
    N_pred = (n - np.searchsorted(score_asc, thresholds, side="left")).astype(np.float64)

    # Collect compact indices inside union of l_max intervals (disjoint sorted intervals from new_sequence)
    # Note: for every window in 0..windowSize, all segments of L and seq lie strictly inside union(l_max)!
    # Pre-extract compact slices for each segment in l_max
    # Build mapping from original index -> compact index inside union(l_max)
    seg_slices = []
    compact_len = 0
    for s0, s1 in l_max:
        seg_slices.append((s0, s1 + 1, compact_len))
        compact_len += (s1 - s0 + 1)

    # Map original array values on union(l_max)
    score_compact = np.empty(compact_len, dtype=np.float64)
    for s0, s1_ex, off in seg_slices:
        score_compact[off : off + (s1_ex - s0)] = score[s0:s1_ex]

    # Precompute pred_compact: shape (thre, compact_len) bool -> float64
    # compact_len is usually small (e.g. 500-15000); compute in threshold chunks if large
    # Actually (250, 15000) bool is only 3.75 MB! Even for compact_len=100000 it's 25 MB.
    pred_compact = (score_compact[None, :] >= thresholds[:, None])  # (thre, compact_len) bool

    # Build helper to map any [a, b] inside union(l_max) to compact [ca, cb_ex]
    # Because segments in l_max are sorted & disjoint, find containing segment via searchsorted
    l_starts = np.array([s[0] for s in seg_slices], dtype=np.int64)

    def to_compact(a, b_incl):
        si = int(np.searchsorted(l_starts, a, side="right")) - 1
        s0, s1_ex, off = seg_slices[si]
        return off + (a - s0), off + (b_incl + 1 - s0)

    # Precompute compact mask for original `seq` (always set to 1 in official code!)
    seq_compact_mask = np.zeros(compact_len, dtype=bool)
    for s0, s1 in seq:
        ca, cb = to_compact(s0, s1)
        seq_compact_mask[ca:cb] = True

    # For each segment in seq, base TP from seq itself is pred_compact[:, seq_compact_mask].sum(axis=1)
    # Wait: in official code:
    #   for seg in L: labels[seg] = labels_extended[seg] * pred[seg]; existence += any(pred[seg])
    #   for seg in seq: labels[seg] = 1
    #   TP = dot(labels, pred), N_labels = sum(labels)
    # Notice algebraically for any point x in union(l_max):
    #   - If x in seq: labels[x] = 1 ALWAYS, so labels[x]*pred[x] = pred[x], labels[x] = 1.
    #   - If x in L \ seq: labels[x] = labels_extended[x] * pred[x], so
    #       labels[x] * pred[x] = labels_extended[x] * pred[x]^2 = labels_extended[x] * pred[x] (since pred is 0/1!)
    #       AND labels[x] itself is ALSO labels_extended[x] * pred[x]!
    #   - If x not in (L union seq): labels_extended[x] = 0 so contributes 0 to both TP and N_labels!
    # Therefore:
    #   extra_sum(window, k) = sum_{x in L \ seq} labels_extended[x] * pred[k, x]  = (pred_compact @ w_ext_nonseq) !
    #   TP(window, k)       = TP_seq[k] + extra_sum(window, k)
    #   N_labels(window, k) = P + extra_sum(window, k)
    # WHOA! A SINGLE MATRIX-VECTOR MULTIPLY replaces 250 * |L| Python loops!!

    pred_f = pred_compact.astype(np.float64)  # (thre, compact_len)
    TP_seq = pred_f[:, seq_compact_mask].sum(axis=1)  # (thre,)

    # Precompute labels_extended compact vector for all windows? Even simpler, loop window = 0..windowSize
    # Inside each window, building w_ext_nonseq takes O(sum |L|) microseconds, and pred_f @ w_ext_nonseq is 1 BLAS gemv!
    # Actually we can stack W_ext across ALL windows -> ONE single BLAS GEMM: (thre, compact_len) @ (compact_len, windowSize+1)!!
    W_ext = np.zeros((compact_len, windowSize + 1), dtype=np.float64)
    exist_mat = np.zeros((thre, windowSize + 1), dtype=np.float64)

    # Precompute cumulative sum of pred_compact along compact axis for O(1) range any() checks!
    pred_cs = np.zeros((thre, compact_len + 1), dtype=np.int32)
    np.cumsum(pred_compact, axis=1, out=pred_cs[:, 1:])

    for w_idx in range(windowSize + 1):
        labels_ext_full = grader.sequencing(labels_original, seq, w_idx)
        L_w = grader.new_sequence(labels_ext_full, seq, w_idx)
        # Copy labels_ext on L_w segments excluding seq_compact_mask
        col = np.zeros(compact_len, dtype=np.float64)
        n_L = len(L_w)
        ex_cnt = np.zeros(thre, dtype=np.float64)
        for a, b in L_w:
            ca, cb = to_compact(a, b)
            col[ca:cb] = labels_ext_full[a : b + 1]
            # any(pred[a:b+1]) == (pred_cs[:, cb] - pred_cs[:, ca] > 0)
            ex_cnt += ((pred_cs[:, cb] - pred_cs[:, ca]) > 0)
        col[seq_compact_mask] = 0.0
        W_ext[:, w_idx] = col
        exist_mat[:, w_idx] = ex_cnt / max(n_L, 1)

    # Single BLAS GEMM: (thre, compact_len) @ (compact_len, windowSize+1) -> (thre, windowSize+1)
    extra = pred_f @ W_ext  # (thre, W)
    TP_mat = TP_seq[:, None] + extra
    N_labels_mat = float(P) + extra
    P_new = 0.5 * (float(P) + N_labels_mat)
    recall = np.minimum(TP_mat / P_new, 1.0)
    TPR = recall * exist_mat  # (thre, W)
    FP = N_pred[:, None] - TP_mat
    N_new = float(n) - P_new
    FPR = FP / N_new
    Prec = TP_mat / N_pred[:, None]  # (thre, W)

    # Pad endpoints matching RangeAUC_volume_opt exactly:
    # TF_list: row 0 = [0, 0], rows 1..thre = [TPR, FPR], row thre+1 = [1, 1]
    W = windowSize + 1
    zeros = np.zeros((1, W), dtype=np.float64)
    ones = np.ones((1, W), dtype=np.float64)
    TPR_pad = np.vstack([zeros, TPR, ones])   # (thre+2, W)
    FPR_pad = np.vstack([zeros, FPR, ones])   # (thre+2, W)

    width_roc = FPR_pad[1:, :] - FPR_pad[:-1, :]
    height_roc = 0.5 * (TPR_pad[1:, :] + TPR_pad[:-1, :])
    auc_3d = np.sum(width_roc * height_roc, axis=0)

    width_pr = TPR_pad[1:-1, :] - TPR_pad[:-2, :]  # (thre, W)
    ap_3d = np.sum(width_pr * Prec, axis=0)

    return float(np.mean(auc_3d)), float(np.mean(ap_3d))


def fast_metrics(score: np.ndarray, labels: np.ndarray, slidingWindow: int = 100):
    """Fast exact core metrics (AUC-ROC, AUC-PR, VUS-ROC, VUS-PR) for rapid Tuning iterations."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    score = np.nan_to_num(np.asarray(score, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0)
    labels = np.asarray(labels, dtype=int).ravel()
    vus_roc, vus_pr = fast_vus_exact(labels, score, slidingWindow)
    auc_roc = float(roc_auc_score(labels, score))
    auc_pr = float(average_precision_score(labels, score))
    return {"VUS-PR": vus_pr, "VUS-ROC": vus_roc, "AUC-PR": auc_pr, "AUC-ROC": auc_roc}


if __name__ == "__main__":
    import time
    rng = np.random.default_rng(123)
    for T, sw in [(5000, 40), (30000, 120)]:
        y = np.zeros(T, dtype=int)
        y[500:580] = 1
        y[2000:2150] = 1
        s = rng.standard_normal(T) + 1.5 * y
        t0 = time.perf_counter()
        _, _, _, _, vr0, vp0 = basic_metricor().RangeAUC_volume_opt(y, s, sw, 250)
        t_ref = time.perf_counter() - t0
        t0 = time.perf_counter()
        vr1, vp1 = fast_vus_exact(y, s, sw, 250)
        t_fast = time.perf_counter() - t0
        print(f"T={T} sw={sw}: ref=({vr0:.12f}, {vp0:.12f}) [{t_ref:.3f}s] | fast=({vr1:.12f}, {vp1:.12f}) [{t_fast:.4f}s] | diff=({abs(vr0-vr1):.2e}, {abs(vp0-vp1):.2e}) | speedup={t_ref/t_fast:.1f}x")
        assert abs(vr0 - vr1) < 1e-12 and abs(vp0 - vp1) < 1e-12
    print("UNIT_TEST_PASS")
