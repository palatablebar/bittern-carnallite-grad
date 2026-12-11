"""Data contracts for proximal micro-batch carnallite gradient accumulation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


class GenerationFenceError(RuntimeError):
    """Raised when a gradient stage or commit carries a stale fence epoch."""


@dataclass(frozen=True)
class AccumulatorConfig:
    """Hyperparameters for proximal L2-regularized micro-batch updates."""

    feature_dim: int = 4
    base_learning_rate: float = 0.08
    seasonal_decay: float = 0.05
    proximal_l2: float = 0.02
    max_grad_norm: float = 2.5
    decimal_precision: int = 30


@dataclass(frozen=True)
class ModelWeightsState:
    """Versioned model parameters fenced by generation and baseline version."""

    weights: tuple[Decimal, ...]
    bias: Decimal
    step: int
    generation: int
    baseline_version: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize model parameters with exact decimal strings."""
        return {
            "weights": [str(w) for w in self.weights],
            "bias": str(self.bias),
            "step": self.step,
            "generation": self.generation,
            "baseline_version": self.baseline_version,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ModelWeightsState":
        """Restore weights state from a serialized dictionary."""
        return cls(
            weights=tuple(Decimal(str(w)) for w in payload["weights"]),
            bias=Decimal(str(payload["bias"])),
            step=int(payload["step"]),
            generation=int(payload["generation"]),
            baseline_version=int(payload["baseline_version"]),
        )


@dataclass(frozen=True)
class GradientStepResult:
    """Audit record produced by committing a gradient accumulation step."""

    state: ModelWeightsState
    effective_lr: Decimal
    raw_grad_norm: Decimal
    clipped_grad_norm: Decimal
    was_clipped: bool
    sample_count: int
    total_weight: Decimal
    grad_weights: tuple[Decimal, ...]
    grad_bias: Decimal
