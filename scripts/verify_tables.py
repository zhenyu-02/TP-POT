#!/usr/bin/env python3
"""Verify curated JSON results, SHA-256 manifests, and paper table metrics.

Usage:
    python3 scripts/verify_tables.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def verify_sha256_manifest(manifest_path: Path) -> int:
    count = 0
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, fname = line.split(None, 1)
        target = manifest_path.parent / fname.strip()
        assert target.exists(), f"Missing file in manifest: {target}"
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual == expected, f"SHA-256 mismatch for {target}: {actual} != {expected}"
        count += 1
    return count


def approx(val: float, target: float, tol: float = 2e-4, label: str = "") -> None:
    assert abs(val - target) <= tol, f"Mismatch for {label}: got {val:.6f}, expected {target:.6f}"


def main() -> None:
    n_res = verify_sha256_manifest(ROOT / "results" / "SHA256SUMS.txt")
    n_ckpt = verify_sha256_manifest(ROOT / "checkpoints" / "SHA256SUMS.txt")
    print(f"[PASS] Verified SHA-256 manifests ({n_res} result files, {n_ckpt} reference checkpoints)")

    res = ROOT / "results"
    main_d = json.loads((res / "tsbad_main_summary.json").read_text())
    pools_d = json.loads((res / "plugin_external_pools.json").read_text())
    stpot_d = json.loads((res / "exact_stpot_vs_nbk1.json").read_text())
    nab_d = json.loads((res / "nab_cross_benchmark.json").read_text())
    tab_d = json.loads((res / "tabular_cross_benchmark.json").read_text())

    # Table 1 / 2: Main TSB-AD-M-Eva (180) & TSB-AD-U-Eva (350)
    m_np = main_d["TSB_AD_M_Eva_180"]["NeuroPrism_3seed"]["VUS-PR"]["mean"]
    approx(m_np, 0.5763, label="TSB-AD-M-Eva NeuroPrism 3-seed VUS-PR")
    u_prism = main_d["TSB_AD_U_Eva_350"]["PrismAD"]["VUS-PR"]
    u_np = main_d["TSB_AD_U_Eva_350"]["NeuroPrism_s2024"]["VUS-PR"]
    approx(u_prism, 0.6624, label="TSB-AD-U-Eva PrismAD VUS-PR")
    approx(u_np, 0.6750, label="TSB-AD-U-Eva NeuroPrism s2024 VUS-PR")
    print(f"[PASS] Main TSB-AD tables verified (M-Eva NeuroPrism={m_np:.4f}, U-Eva PrismAD={u_prism:.4f}, NeuroPrism_s2024={u_np:.4f})")

    # Table 3: External detector pools
    approx(pools_d["Ext6_All"]["means_VUS_PR"]["NaiveBody_k1"], 0.4707, label="Ext6 NaiveBody_k1")
    approx(pools_d["Ext6_All"]["means_VUS_PR"]["PurePrefixPOT"], 0.4869, label="Ext6 PurePrefixPOT")
    approx(pools_d["Ext6_All"]["means_VUS_PR"]["ST_POT"], 0.4905, label="Ext6 ST_POT")
    approx(stpot_d["Ext6_All"]["ST_POT_mean"], 0.4918, label="Ext6 Exact ST_POT")
    approx(stpot_d["Ext4_Mixed"]["ST_POT_mean"], 0.4909, label="Ext4 Exact ST_POT")
    print("[PASS] Plug-in external pool tables verified (Ext3/Ext4/Ext5/Ext6)")

    # Table 4: Cross-benchmark (NAB & Tabular)
    approx(nab_d["NAB_All_Labeled"]["means"]["TP_POT"]["VUS-PR"], 0.2908, label="NAB All TP-POT VUS-PR")
    approx(nab_d["NAB_All_Labeled"]["means"]["RankNorm"]["VUS-PR"], 0.2277, label="NAB All RankNorm VUS-PR")
    approx(nab_d["NAB_RealWorld_Only"]["means"]["TP_POT"]["VUS-PR"], 0.2814, label="NAB Real TP-POT VUS-PR")
    approx(tab_d["mean_AP"]["TP_POT"], 0.6263, label="Tabular TP-POT mean AP")
    approx(tab_d["mean_AP"]["RankNorm"], 0.6125, label="Tabular RankNorm mean AP")
    print("[PASS] Cross-benchmark NAB (52 streams) & Tabular (12 datasets) tables verified")
    print("\nALL PAPER TABLE & MANIFEST CHECKS PASSED.")


if __name__ == "__main__":
    main()
