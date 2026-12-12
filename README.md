# TP-POT / PrismAD / NeuroPrism

[English](README.md) | [简体中文](README.zh-CN.md) | [**Preprint PDF**](paper/TP-POT_preprint.pdf) | [**Lean 4 & Z3 Proofs**](proofs/README.md)

**Strictly causal, zero-parameter upper-tail calibration for heterogeneous time-series anomaly detection** — paired with a 5-axis zero-training detector (**PrismAD**) and a compact 100K-param neural branch (**NeuroPrism**), backed by **zero-`sorry` Lean 4 and SymPy/Z3 proofs**.

![TP-POT, PrismAD, and NeuroPrism architecture](docs/figures/fig2_architecture.png)

## Why TP-POT?

Combining heterogeneous anomaly detectors often performs *worse* than the best single model because heavy-tailed detectors drown bounded ones under $z$-score/IQR scaling, while rank normalization saturates above the training maximum.

- **Two-point upper-tail pinning (0 params, causal)**: anchors every detector directly at prefix quantiles $(Q_{95,\text{tr}}, Q_{99.5,\text{tr}})$ with unbounded $\operatorname{asinh}$ continuation — no tail-index ($\hat{\xi}$) fitting required.
- **Fast & strong without pretraining**: across 530 blind `TSB-AD` streams and 52 `NAB` streams (hyperparameters locked once on 20 tuning series), `PrismAD` runs in **3.55 min on a single T4** (**82× faster** than `AxonAD`), and `NeuroPrism` reaches **0.5763 VUS-PR** on `TSB-AD-M`.
- **Machine-verified theory**: every algebraic, order-theoretic, and discretization claim in Proposition 2.1 and Theorem 2.2(a)–(d) is kernel-checked in [`proofs/TPPOT.lean`](proofs/TPPOT.lean) (`< 1s`, **0 `sorry`**, zero dependencies) and [`proofs/verify_proofs.py`](proofs/verify_proofs.py).

## Headline Results

| Method | Pretrained? | TSB-AD-M (180) VUS-PR↑ | TSB-AD-U (350) VUS-PR↑ | T4 Time (M) |
|---|:---:|---:|---:|---:|
| USAD / AxonAD (official `TSB_AD` self-run) | No | 0.4008 / 0.4862 | 0.36\* / 0.43\* | 42 m / 291 m |
| TimeRCD / TSPulse (leaderboard `303dffb`) | Yes | 0.32\* / 0.39\* | 0.52\* / 0.55\* | — |
| Syntropic / CHARM† (offline full-series norm) | Yes / API | — / 0.54† | 0.67\* / 0.68† | — |
| **TP-POT Causal (Ours, 0 params, 0 test stats)** | **No** | 0.5385 | **0.6734** | **3.55 m** |
| **PrismAD (Ours, 0 params, +batch guard)** | **No** | <u>0.5645</u> | 0.6610 | **3.55 m** |
| **NeuroPrism (Ours, +100K per-series MAE)** | **No** | **0.5763** ± .0010 | <u>0.6716</u> ± .0030 | 30.6 m |

- **Plug-in generality**: on untouched external `TSB-AD` detectors (zero PrismAD axes), `TP-POT` rescues body-normalized ensembles (**+4.57 pp** over `NaiveBody` on `5-ext`).
- **Independent benchmark**: on 52 labeled **Numenta `NAB`** streams (zero retuning), causal `TP-POT` ranks **#1 among all 9 calibrators** (**0.2908 VUS-PR**).

<details>
<summary><b>More figures, plug-in tables, checkpoints & repository layout</b></summary>

![Calibration trilemma and blind OPPORTUNITY rescue](docs/figures/fig1_motivation.png)

**External Plug-In Pools (`TSB-AD-M-Eva`, 180 series, zero PrismAD axes, VUS-PR↑):**

| Calibrator | 5-ext | 4-mix | 3-deep | 6-all | NAB (52) | Tabular (12, AP) |
|---|---:|---:|---:|---:|---:|---:|
| `RankNorm` | 0.3637 | 0.3670 | 0.4172 | 0.3821 | 0.2277 | 0.6125 |
| `NaiveBody` (`asinh`) | 0.3871 | 0.4819 | 0.4946 | 0.4707 | 0.2723 | 0.6289 |
| `ParamGPD` (`-log p`) | 0.4285 | 0.4607 | 0.4924 | 0.4879 | 0.2721 | 0.6238 |
| **TP-POT Causal (Ours)** | <u>0.4328</u> | <u>0.4853</u> | <u>0.4946</u> | 0.4869 | **0.2908** | 0.6263 |
| **ST-POT (Ours, +Batch)** | **0.4334** | **0.4909** | **0.4980** | **0.4918** | 0.2900 | — |

*(Scope note: `ProbitRank` leads i.i.d. tabular density detectors at `0.6411` AP; `TP-POT`'s core gains are on multi-detector temporal streams under VUS-PR.)*

**Layout:** `tppot/` (core API) · `proofs/` (Lean 4 & SymPy/Z3) · `scripts/` (TSB-AD / NAB / table verifier) · `results/` (verified JSONs + SHA-256) · `checkpoints/` (reference `ChannelMAEV2` `.pt` weights + SHA-256; see [`checkpoints/README.md`](checkpoints/README.md)) · `paper/` (preprint PDF).

</details>

## Quickstart

```bash
git clone https://github.com/zhenyu-02/TP-POT.git && cd TP-POT
python3 -m pip install -e .

python3 -m unittest discover -s tests -v   # CPU unit tests
python3 scripts/verify_tables.py           # Check SHA-256 & paper tables
```

```python
from tppot import st_pot_calibrate_and_fuse, score_prism_ad, score_neuroprism

# 1. Plug TP-POT onto ANY external detector scores (dict of 1D arrays, length T)
fused = st_pot_calibrate_and_fuse({"iforest": s1, "pca": s2, "ae": s3}, tr_len=500, causal_only=True)

# 2. Run standalone zero-training PrismAD or +100K NeuroPrism on X of shape (T, C)
scores = score_prism_ad(X[:500], X)                    # 0 params
scores = score_neuroprism(X[:500], X, seed=2024)       # +100K per-series ChannelMAE
```

**Verify formal proofs (Lean 4 + SymPy/Z3):**

```bash
lean proofs/TPPOT.lean          # < 1s, 0 sorry, zero Mathlib needed
python3 proofs/verify_proofs.py # SymPy + Z3 + 2,000-trial code check
```

## Citation & License

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) or cite:

```bibtex
@article{wang2026tppot,
  author = {Wang, Zhenyu},
  title  = {Two-Point Upper-Tail Calibration for Heterogeneous Time Series Anomaly Detection},
  year   = {2026},
  url    = {https://github.com/zhenyu-02/TP-POT}
}
```
