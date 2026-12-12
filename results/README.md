# Curated Experimental Results

This directory contains the verified, path-scrubbed JSON summaries backing every benchmark table and mechanism figure in our preprint (`paper/TP-POT_preprint.pdf`).

| File | Contents | Paper Location |
|---|---|---|
| `tsbad_main_summary.json` | Main `TSB-AD-M-Eva` (180), `TSB-AD-U-Eva` (350), Tuning splits, and official `TSB-AD` `get_metrics` audit | Tables 1–2 |
| `ablation_and_sensitivity.json` | 6 official `TSB-AD` metrics (`VUS-PR`, `VUS-ROC`, `AUC-PR`, `Standard-F1`, `R-based-F1`, `Affiliation-F`), 10 calibrators × 4 external detector pools, `Fixed-T_tr` decoupling, and `0–5%` prefix contamination | Tables 2–3, Fig. 3 |
| `plugin_external_pools.json` | Exact `Naive-Body` vs `TP-POT` (`kappa=1` and `kappa=4`) across `Ext3_DeepOnly`, `Ext4_Mixed`, `Ext5_NoAxon`, and `Ext6_All` | Table 3, Appendix |
| `exact_stpot_vs_nbk1.json` | Exact `ST-POT` (official `s=1` scale) vs `Naive-Body` head-to-head on `Ext4_Mixed` and `Ext6_All` | Table 3 |
| `nab_cross_benchmark.json` | External cross-benchmark evaluation on 52 labeled Numenta `NAB` streams (all labeled & 46 real-world subset) | Table 4 |
| `tabular_cross_benchmark.json` | External cross-domain evaluation on 12 tabular anomaly detection datasets | Table 4 |

Verify checksums and cross-check every JSON metric against our paper tables in one command:

```bash
shasum -a 256 -c results/SHA256SUMS.txt
python3 scripts/verify_tables.py
```
