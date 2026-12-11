"""Contracts for trimmed-anchor shift-invariant brine feature scaling."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


@dataclass(frozen=True)
class NormConfig:
    """Configuration controlling anchor trimming and variance guards."""

    trim_fraction: float = 0.1
    variance_floor: float = 1e-12
    decimal_precision: int = 30


@dataclass(frozen=True)
class NormSnapshot:
    """Versioned shift-invariant normalization statistics."""

    baseline_version: int
    feature_names: tuple[str, ...]
    anchors: tuple[Decimal, ...]
    means: tuple[Decimal, ...]
    variances: tuple[Decimal, ...]
    scales: tuple[Decimal, ...]
    zero_variance_flags: tuple[bool, ...]
    sample_count: int
    total_weight: Decimal
    is_empty: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize snapshot using exact decimal strings."""
        return {
            "baseline_version": self.baseline_version,
            "feature_names": list(self.feature_names),
            "anchors": [str(v) for v in self.anchors],
            "means": [str(v) for v in self.means],
            "variances": [str(v) for v in self.variances],
            "scales": [str(v) for v in self.scales],
            "zero_variance_flags": list(self.zero_variance_flags),
            "sample_count": self.sample_count,
            "total_weight": str(self.total_weight),
            "is_empty": self.is_empty,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "NormSnapshot":
        """Restore a versioned normalization snapshot from serialized dict."""
        return cls(
            baseline_version=int(payload["baseline_version"]),
            feature_names=tuple(str(name) for name in payload["feature_names"]),
            anchors=tuple(Decimal(str(v)) for v in payload["anchors"]),
            means=tuple(Decimal(str(v)) for v in payload["means"]),
            variances=tuple(Decimal(str(v)) for v in payload["variances"]),
            scales=tuple(Decimal(str(v)) for v in payload["scales"]),
            zero_variance_flags=tuple(bool(f) for f in payload["zero_variance_flags"]),
            sample_count=int(payload["sample_count"]),
            total_weight=Decimal(str(payload["total_weight"])),
            is_empty=bool(payload.get("is_empty", False)),
        )


@dataclass(frozen=True)
class ScaledObservation:
    """Single centered and scaled pond observation with exact decimal fields."""

    sample_id: str
    pond_id: str
    solar_day_ts: int
    scaled_features: tuple[Decimal, ...]
    target_yield: Decimal
    weight: Decimal
    baseline_version: int

    def canonical_key(self) -> tuple[str, str, int]:
        """Return stable ordering key aligned with raw ingestion."""
        return (self.sample_id, self.pond_id, self.solar_day_ts)

    def features_as_floats(self) -> tuple[float, ...]:
        """Expose float view of scaled features for downstream telemetry."""
        return tuple(float(val) for val in self.scaled_features)
