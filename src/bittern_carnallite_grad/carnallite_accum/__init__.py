"""Proximal L2-regularized micro-batch gradient accumulator for carnallite yield."""

from .contracts import (
    AccumulatorConfig,
    GenerationFenceError,
    GradientStepResult,
    ModelWeightsState,
)
from .service import CarnalliteAccumService

__all__ = [
    "AccumulatorConfig",
    "GenerationFenceError",
    "GradientStepResult",
    "ModelWeightsState",
    "CarnalliteAccumService",
]
