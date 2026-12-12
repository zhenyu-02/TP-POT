"""
CPU unit tests for TP-POT, ST-POT, PrismAD, and ChannelMAEV2.
Verifies:
  1. Exact positive affine invariance (Proposition 2.1) for both TP-POT and ST-POT.
  2. Exact two-point quantile pinning & unboundedness past prefix max (Theorem 2.2(a)).
  3. Exact ChannelMAEV2 trainable parameter count (~100K across C_eff in {1, 10, 32}).
  4. End-to-end synthetic round trip on multivariate (C=8) and univariate (C=1) streams.
"""
import math
import unittest
import numpy as np
import torch

from tppot import (
    tp_pot_calibrate,
    st_pot_calibrate_and_fuse,
    fuse_consensus_peak,
    score_tp_pot_causal,
    score_prism_ad,
    ChannelMAEV2,
)


class TestTPPOT(unittest.TestCase):
    def test_positive_affine_invariance(self):
        rng = np.random.default_rng(2024)
        T, tr = 800, 320
        axes = {f"m{i}": rng.standard_normal(T) * (i + 1.5) + (i * 10.0) for i in range(4)}
        axes_scaled = {k: (3.7 * (i + 1)) * v - 42.5 * i for i, (k, v) in enumerate(axes.items())}

        s1_causal = st_pot_calibrate_and_fuse(axes, tr, causal_only=True)
        s2_causal = st_pot_calibrate_and_fuse(axes_scaled, tr, causal_only=True)
        self.assertLess(float(np.max(np.abs(s1_causal - s2_causal))), 1e-5)

        s1_batch = st_pot_calibrate_and_fuse(axes, tr, causal_only=False)
        s2_batch = st_pot_calibrate_and_fuse(axes_scaled, tr, causal_only=False)
        self.assertLess(float(np.max(np.abs(s1_batch - s2_batch))), 1e-5)

    def test_two_point_pinning_and_unboundedness(self):
        rng = np.random.default_rng(42)
        x_tr = rng.lognormal(mean=0.0, sigma=0.8, size=2000)
        u, qhi = np.percentile(x_tr, [95.0, 99.5])
        x_max = float(np.max(x_tr))
        probes = np.array([u, qhi, x_max + 5.0, x_max + 50.0, x_max + 500.0])
        x = np.concatenate([x_tr, probes])
        z = tp_pot_calibrate(x, tr_len=len(x_tr), knee=6.0)
        c6 = 1.0 + 6.0 * math.asinh(1.0 / 6.0)
        self.assertAlmostEqual(float(z[len(x_tr)]), 1.0, places=5)
        self.assertAlmostEqual(float(z[len(x_tr) + 1]), c6, places=5)
        # Strictly increasing past prefix maximum
        tail_scores = z[len(x_tr) + 2 :]
        self.assertTrue(np.all(np.diff(tail_scores) > 0.0))

    def test_channel_mae_parameter_count(self):
        for c_eff, expected in [(1, 99986), (10, 100562), (32, 101970)]:
            model = ChannelMAEV2(num_channels=c_eff, d_model=64)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            self.assertEqual(n_params, expected)

    def test_synthetic_multivariate_and_univariate_roundtrip(self):
        rng = np.random.default_rng(7)
        t = np.linspace(0, 40 * np.pi, 1000)
        # Multivariate C=6 with injected anomaly at [700:760]
        X = np.stack([np.sin(t + 0.4 * c) + 0.05 * rng.standard_normal(1000) for c in range(6)], axis=1)
        X[700:760, 0] += 4.0
        X[700:760, 1] = 0.0  # sensor freeze
        sc_tp = score_tp_pot_causal(X[:400], X)
        sc_pr = score_prism_ad(X[:400], X)
        self.assertEqual(sc_tp.shape, (1000,))
        self.assertEqual(sc_pr.shape, (1000,))
        self.assertGreater(float(sc_pr[700:760].mean()), float(sc_pr[400:680].mean()) + 1.0)

        # Univariate C=1
        X1 = X[:, :1]
        sc_u = score_tp_pot_causal(X1[:400], X1)
        self.assertEqual(sc_u.shape, (1000,))
        self.assertTrue(np.all(np.isfinite(sc_u)))


if __name__ == "__main__":
    unittest.main()
