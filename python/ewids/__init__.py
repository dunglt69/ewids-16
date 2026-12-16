"""EWIDS-16: Passive Dual-Core 2.4 GHz Wi-Fi Intrusion Detection System."""

from ewids.features import (
    AWID3_SCENARIOS,
    EWIDS_16_FEATURES,
    FEATURE_POOL_32,
    WINDOW_SEC,
)
from ewids.model import (
    EWIDSDetector,
    RobustNormalScaler,
    causal_median3_filter,
    causal_spike_filter,
    sym_log1p,
)

__all__ = [
    "AWID3_SCENARIOS",
    "EWIDS_16_FEATURES",
    "FEATURE_POOL_32",
    "WINDOW_SEC",
    "EWIDSDetector",
    "RobustNormalScaler",
    "causal_median3_filter",
    "causal_spike_filter",
    "sym_log1p",
]
__version__ = "1.0.2"
