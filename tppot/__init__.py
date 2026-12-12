"""
TP-POT: Two-Point Upper-Tail Calibration for Heterogeneous Time Series Anomaly Detection.

Public API:
  - tp_pot_calibrate: Strictly causal two-point upper-tail POT calibration (zero test statistics).
  - st_pot_calibrate_and_fuse: Two-point POT calibration with optional offline batch guard & trust.
  - score_prism_ad: Zero-training 5-axis multi-physics anomaly detector (PrismAD).
  - score_neuroprism: Multi-physics + 100K-parameter FP32 ChannelMAE detector (NeuroPrism).
"""
from .calibration import (
    tp_pot_calibrate,
    st_pot_calibrate_and_fuse,
    fuse_consensus_peak,
    naive_body_calibrate,
    rank_norm_calibrate,
)
from .detectors import (
    extract_physical_axes,
    score_tp_pot_causal,
    score_prism_ad,
    score_neuroprism,
    ChannelMAEV2,
)

__version__ = "1.0.0"

__all__ = [
    "tp_pot_calibrate",
    "st_pot_calibrate_and_fuse",
    "fuse_consensus_peak",
    "naive_body_calibrate",
    "rank_norm_calibrate",
    "extract_physical_axes",
    "score_tp_pot_causal",
    "score_prism_ad",
    "score_neuroprism",
    "ChannelMAEV2",
]
