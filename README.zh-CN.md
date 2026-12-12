# TP-POT / PrismAD / NeuroPrism

[English](README.md) | [简体中文](README.zh-CN.md) | [**论文预印本 PDF**](paper/TP-POT_preprint.pdf) | [**Lean 4 / Z3 形式化证明**](proofs/README.md)

**零参数、严格因果的时间序列异构检测器上尾校准算子**——配套 5 轴零训练检测器（**PrismAD**）与轻量 100K 参数神经分支（**NeuroPrism**），全部理论定理均通过 **Lean 4（0 `sorry`）与 SymPy/Z3 双重机器验证**。

![TP-POT、PrismAD 与 NeuroPrism 架构图](docs/figures/fig2_architecture.png)

## 解决什么问题？

直接把多个互补的异常检测器拼在一起，效果往往**反而低于最强单模型**：传统 $z$-score/IQR 缩放会让重尾检测器的噪声淹没有界信号，而排名归一化在超过训练集最大值后会直接饱和。

- **双上尾分位数锚定（0 参数、严格因果）**：将任意检测器直接对齐到正常前缀的两个上尾分位数 $(Q_{95,\text{tr}}, Q_{99.5,\text{tr}})$，并用无界 $\operatorname{asinh}$ 平滑延拓——**无需拟合脆弱的 GPD 尾指数 $\hat{\xi}$**。
- **无预训练、高精度且极快**：参数仅在 20 条调参序列上锁定一次，盲测 530 条 `TSB-AD` 与 52 条 `NAB`：`PrismAD` 单卡 T4 仅需 **3.55 分钟**（比 `AxonAD` 快 **82×**），`NeuroPrism` 在 `TSB-AD-M` 达到 **0.5763 VUS-PR**。
- **双重机器形式化证明**：命题 2.1 与定理 2.2(a)–(d) 已在 [`proofs/TPPOT.lean`](proofs/TPPOT.lean)（Lean 4 **< 1 秒**编译、**0 `sorry`**、零第三方库依赖）与 [`proofs/verify_proofs.py`](proofs/verify_proofs.py) 中完成验证。

## 核心实验结果

| 方法 | 预训练 | TSB-AD-M (180) VUS-PR↑ | TSB-AD-U (350) VUS-PR↑ | T4 耗时 (M) |
|---|:---:|---:|---:|---:|
| USAD / AxonAD（官方 `TSB_AD` 同协议复现） | 否 | 0.4008 / 0.4862 | 0.36\* / 0.43\* | 42 / 291 分钟 |
| TimeRCD / TSPulse（榜单 `303dffb`） | 是 | 0.32\* / 0.39\* | 0.52\* / 0.55\* | — |
| Syntropic / CHARM†（离线全序列归一化） | 是 / API | — / 0.54† | 0.67\* / 0.68† | — |
| **TP-POT 严格因果版（0 参数，零测试统计量）** | **否** | 0.5385 | **0.6734** | **3.55 分钟** |
| **PrismAD（0 参数，+批量漂移保护）** | **否** | <u>0.5645</u> | 0.6610 | **3.55 分钟** |
| **NeuroPrism（+100K 逐序列 MAE）** | **否** | **0.5763** ± .0010 | <u>0.6716</u> ± .0030 | 30.6 分钟 |

- **即插即用**：直接挂载到未改动的外部 `TSB-AD` 检测器池（零 PrismAD 轴），在 `5-ext` 上比 `NaiveBody` 提升 **+4.57 pp**。
- **独立跨基准**：在 52 条 **Numenta `NAB`** 序列上零调参评测，严格因果 `TP-POT` 在 9 种校准/融合方法中排名 **第 1**（**0.2908 VUS-PR**）。

<details>
<summary><b>展开查看：动机图、外部检测器池完整表、权重说明与目录结构</b></summary>

![校准三难困境与盲测 OPPORTUNITY 对比](docs/figures/fig1_motivation.png)

**外部检测器池即插即用对照（`TSB-AD-M-Eva` 180 条，零 PrismAD 轴，VUS-PR↑）：**

| 校准器 | 5-ext | 4-mix | 3-deep | 6-all | NAB (52) | 表格 (12, AP) |
|---|---:|---:|---:|---:|---:|---:|
| `RankNorm` | 0.3637 | 0.3670 | 0.4172 | 0.3821 | 0.2277 | 0.6125 |
| `NaiveBody` (`asinh`) | 0.3871 | 0.4819 | 0.4946 | 0.4707 | 0.2723 | 0.6289 |
| `ParamGPD` (`-log p`) | 0.4285 | 0.4607 | 0.4924 | 0.4879 | 0.2721 | 0.6238 |
| **TP-POT 严格因果版（Ours）** | <u>0.4328</u> | <u>0.4853</u> | <u>0.4946</u> | 0.4869 | **0.2908** | 0.6263 |
| **ST-POT（Ours，+批量层）** | **0.4334** | **0.4909** | **0.4980** | **0.4918** | 0.2900 | — |

*（适用边界：在独立同分布表格任务上 `ProbitRank` 达 `0.6411` AP 领先；`TP-POT` 的主要优势在多检测器时间序列的 VUS-PR 场景。）*

**目录结构**：`tppot/`（核心包）· `proofs/`（Lean 4 与 SymPy/Z3 证明）· `scripts/`（TSB-AD / NAB / 一键验表脚本）· `results/`（核验 JSON + SHA-256）· `checkpoints/`（参考 `ChannelMAEV2` 权重 + SHA-256，见 [`checkpoints/README.md`](checkpoints/README.md)）· `paper/`（预印本 PDF）。

</details>

## 快速开始

```bash
git clone https://github.com/zhenyu-02/TP-POT.git && cd TP-POT
python3 -m pip install -e .

python3 -m unittest discover -s tests -v   # CPU 单元测试
python3 scripts/verify_tables.py           # 校验 SHA-256 与论文表格指标
```

```python
from tppot import st_pot_calibrate_and_fuse, score_prism_ad, score_neuroprism

# 1. 作为即插即用校准器，融合任意外部检测器原始分数（每条长度为 T）
fused = st_pot_calibrate_and_fuse({"iforest": s1, "pca": s2, "ae": s3}, tr_len=500, causal_only=True)

# 2. 直接对时序矩阵 X (T, C) 运行零训练 PrismAD 或 +100K NeuroPrism
scores = score_prism_ad(X[:500], X)                    # 0 参数
scores = score_neuroprism(X[:500], X, seed=2024)       # +100K 逐序列 ChannelMAE
```

**一键运行机器形式化证明校验：**

```bash
lean proofs/TPPOT.lean          # < 1 秒，0 sorry，无需下载 Mathlib
python3 proofs/verify_proofs.py # SymPy + Z3 + 2,000 次随机代码验证
```

## 引用与许可

采用 [MIT License](LICENSE) 开源（另见 [`CITATION.cff`](CITATION.cff)）：

```bibtex
@article{wang2026tppot,
  author = {Wang, Zhenyu},
  title  = {Two-Point Upper-Tail Calibration for Heterogeneous Time Series Anomaly Detection},
  year   = {2026},
  url    = {https://github.com/zhenyu-02/TP-POT}
}
```
