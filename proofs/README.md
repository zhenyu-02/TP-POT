# Machine-Verified Proofs for TP-POT

This directory provides **dual machine verification** for every theoretical claim in our paper (*Two-Point Upper-Tail Calibration for Heterogeneous Time Series Anomaly Detection*):

1. **[`TPPOT.lean`](TPPOT.lean)** — Zero-dependency **Lean 4** formalization (tested on Lean `4.36.0`, **0 `sorry`**, **0 warnings**, **< 1s** to kernel-check without downloading Mathlib).
2. **[`verify_proofs.py`](verify_proofs.py)** — Symbolic + SMT + adversarial Python verification using **SymPy**, **Z3**, and direct testing against our exact NumPy calibrator (`tppot/calibration.py`).

## Quick Verification

```bash
# 1. Lean 4 kernel verification (< 1 second, zero external libraries)
lean proofs/TPPOT.lean

# 2. SymPy + Z3 SMT + 2,000-trial adversarial code check (~2 seconds)
python3 proofs/verify_proofs.py
```

## Coverage & Trust Boundary

| Paper Statement | Lean 4 Kernel (`TPPOT.lean`) | SymPy + Z3 + Code (`verify_proofs.py`) | External Classical Citation |
|---|---|---|---|
| **Proposition 2.1** (Exact positive affine invariance) | `prop21_ratio_invariant`, `prop21_drift_gate_invariant`, `prop21_bulk_drift_invariant` | Z3 UNSAT + 2,000 randomized `TP-POT` code trials (max error `< 1e-10`) | None |
| **Theorem 2.2(a)** (Distribution-free two-point alignment & strict monotonicity) | `thm22a_lower_pin_inclusion`, `thm22a_upper_pin_inclusion`, `thm22a_exact_lower_pin`, `thm22a_exact_upper_pin`, `thm22a_strict_mono_above_u` | SymPy `asinh` positivity & strict derivative + Z3 monotonicity checks | None |
| **Theorem 2.2(b)** (GPD scale cancellation & ensemble ceiling) | `thm22b_beta_cancellation`, `thm22b_ensemble_ceiling` | SymPy exact `xi -> 0` limit (`exp(-s)`) + Z3 ceiling verification | Pickands–Balkema–de Haan GPD limit model |
| **Theorem 2.2(c)** (Exact detection-margin ratio over monotone body scaling) | `thm22c_exact_margin_ratio` | SymPy closed-form cancellation + Z3 invariance to `kappa` and `psi` | None |
| **Theorem 2.2(d)** (Finite-sample empirical quantile convergence) | `thm22d_percentile_discretization_bound`, `thm22d_dkw_triangle` | Z3 integer–real discretization bound + `np.percentile` verification | Massart (1990) tight DKW constant `2 exp(-2 n eps^2)` |

### Why Zero-Dependency Lean 4?
Rather than requiring users to download a multi-gigabyte Mathlib cache just to audit our proofs, `TPPOT.lean` axiomatizes a standard `OrderedField` class and proves every algebraic, order-theoretic, and linear-interpolation discretization theorem from first principles directly inside the Lean 4 kernel. Analytic transcendental properties (e.g., $\lim_{\xi \to 0} (1 + \xi y / \beta)^{-1/\xi} = \exp(-y/\beta)$ and $\frac{d}{dv}(\kappa\,\mathrm{asinh}(v/\kappa)) > 0$) are verified symbolically by SymPy and SMT-checked by Z3 in `verify_proofs.py`.
