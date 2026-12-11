"""Data contracts for deterministic evaporation shard reductions."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class SampleContribution:
    """Exact per-sample weighted sufficient statistics for canonical folding."""

    sample_id: str
    pond_id: str
    solar_day_ts: int
    weight: Decimal
    weighted_features: tuple[Decimal, ...]
    weighted_target: Decimal
    weighted_xy: tuple[Decimal, ...]
    weighted_gram_flat: tuple[Decimal, ...]
    baseline_version: int

    def canonical_key(self) -> tuple[str, str, int]:
        """Return stable sort key independent of batch or shard layout."""
        return (self.sample_id, self.pond_id, self.solar_day_ts)

    def to_dict(self) -> dict[str, Any]:
        """Serialize contribution into exact decimal string fields."""
        return {
            "sample_id": self.sample_id,
            "pond_id": self.pond_id,
            "solar_day_ts": self.solar_day_ts,
            "weight": str(self.weight),
            "weighted_features": [str(v) for v in self.weighted_features],
            "weighted_target": str(self.weighted_target),
            "weighted_xy": [str(v) for v in self.weighted_xy],
            "weighted_gram_flat": [str(v) for v in self.weighted_gram_flat],
            "baseline_version": self.baseline_version,
        }


@dataclass(frozen=True)
class ShardReduction:
    """Deterministic sufficient-statistics reduction for a single pond shard."""

    shard_id: int
    baseline_version: int
    feature_dim: int
    sample_count: int
    weight_sum: Decimal
    feature_sums: tuple[Decimal, ...]
    target_sum: Decimal
    xy_sums: tuple[Decimal, ...]
    gram_flat: tuple[Decimal, ...]
    pond_counts: tuple[tuple[str, int], ...]
    contributions: tuple[SampleContribution, ...]
    reduction_digest: str


@dataclass(frozen=True)
class MergedReduction:
    """Global merged reduction invariant to batching, ordering, and sharding."""

    baseline_version: int
    feature_dim: int
    sample_count: int
    weight_sum: Decimal
    feature_sums: tuple[Decimal, ...]
    target_sum: Decimal
    xy_sums: tuple[Decimal, ...]
    gram_flat: tuple[Decimal, ...]
    pond_counts: tuple[tuple[str, int], ...]
    contributions: tuple[SampleContribution, ...]
    retracted_ponds: tuple[str, ...]
    reduction_digest: str

    def to_summary_dict(self) -> dict[str, Any]:
        """Return compact JSON-serializable summary of merged statistics."""
        return {
            "baseline_version": self.baseline_version,
            "feature_dim": self.feature_dim,
            "sample_count": self.sample_count,
            "weight_sum": str(self.weight_sum),
            "feature_sums": [str(v) for v in self.feature_sums],
            "target_sum": str(self.target_sum),
            "xy_sums": [str(v) for v in self.xy_sums],
            "pond_counts": dict(self.pond_counts),
            "retracted_ponds": list(self.retracted_ponds),
            "reduction_digest": self.reduction_digest,
        }
