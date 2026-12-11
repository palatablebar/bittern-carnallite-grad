"""Trimmed-anchor shift-invariant salinity normalization and scaling."""

from .contracts import (
    NormConfig,
    NormSnapshot,
    ScaledObservation,
)
from .service import (
    SalinityShiftNormService,
    compute_trimmed_anchor,
)

__all__ = [
    "NormConfig",
    "NormSnapshot",
    "ScaledObservation",
    "SalinityShiftNormService",
    "compute_trimmed_anchor",
]
