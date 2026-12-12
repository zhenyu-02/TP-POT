"""
High-level public wrappers for PrismAD (5 zero-training physical axes) and
NeuroPrism (5 physical axes + 100K-parameter FP32 ChannelMAE) under TP-POT / ST-POT.
"""
from __future__ import annotations

import numpy as np

from .calibration import st_pot_calibrate_and_fuse
from ._core.methods_v4 import ChannelMAEV2
from ._core.methods_v6_stpot import score_channel_mae_v3
from ._core.methods_v7_canonical import (
    _extract_pruned_geo_axes as extract_physical_axes,
    score_prism_ad,
    score_neuroprism,
)


def score_tp_pot_causal(data_train: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Strictly causal TP-POT over the 5 zero-training physical axes (zero test statistics)."""
    axes = extract_physical_axes(data_train, data, include_lev=True)
    return st_pot_calibrate_and_fuse(axes, len(data_train), causal_only=True)


__all__ = [
    "extract_physical_axes",
    "score_tp_pot_causal",
    "score_prism_ad",
    "score_neuroprism",
    "ChannelMAEV2",
]
