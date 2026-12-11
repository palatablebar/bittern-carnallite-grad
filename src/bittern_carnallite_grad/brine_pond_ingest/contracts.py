"""Data contracts for solar evaporation pond telemetry ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "baume_density",
    "mg_k_ratio",
    "brine_depth_cm",
    "wind_evap_index",
)


@dataclass(frozen=True)
class BrineSample:
    """Single observation captured from a solar evaporation crystallizer pond."""

    sample_id: str
    pond_id: str
    solar_day_ts: int
    baume_density: float
    mg_k_ratio: float
    brine_depth_cm: float
    wind_evap_index: float
    carnallite_yield_rate: float
    is_dry_pan: bool = False
    weight: float = 1.0

    def feature_tuple(self) -> tuple[float, float, float, float]:
        """Return ordered numeric feature vector."""
        return (
            self.baume_density,
            self.mg_k_ratio,
            self.brine_depth_cm,
            self.wind_evap_index,
        )

    def canonical_key(self) -> tuple[str, str, int]:
        """Return stable sorting key independent of arrival sequence."""
        return (self.sample_id, self.pond_id, self.solar_day_ts)

    def to_dict(self) -> dict[str, Any]:
        """Serialize sample into a plain dictionary."""
        return {
            "sample_id": self.sample_id,
            "pond_id": self.pond_id,
            "solar_day_ts": self.solar_day_ts,
            "baume_density": self.baume_density,
            "mg_k_ratio": self.mg_k_ratio,
            "brine_depth_cm": self.brine_depth_cm,
            "wind_evap_index": self.wind_evap_index,
            "carnallite_yield_rate": self.carnallite_yield_rate,
            "is_dry_pan": self.is_dry_pan,
            "weight": self.weight,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BrineSample":
        """Construct a BrineSample from a decoded JSON mapping."""
        return cls(
            sample_id=str(payload["sample_id"]),
            pond_id=str(payload["pond_id"]),
            solar_day_ts=int(payload["solar_day_ts"]),
            baume_density=float(payload["baume_density"]),
            mg_k_ratio=float(payload["mg_k_ratio"]),
            brine_depth_cm=float(payload["brine_depth_cm"]),
            wind_evap_index=float(payload["wind_evap_index"]),
            carnallite_yield_rate=float(payload["carnallite_yield_rate"]),
            is_dry_pan=bool(payload.get("is_dry_pan", False)),
            weight=float(payload.get("weight", 1.0)),
        )


@dataclass(frozen=True)
class IngestPolicy:
    """Validation and partitioning rules applied during ingestion."""

    cutoff_solar_ts: int | None = None
    shard_count: int = 4
    min_weight: float = 0.0
    deduplicate_ids: bool = True


@dataclass(frozen=True)
class RejectedRecord:
    """Audit record describing why an observation was excluded."""

    sample_id: str
    pond_id: str
    reason: str


@dataclass(frozen=True)
class FilteredBatch:
    """Validated and canonically sorted pond observations ready for scaling."""

    valid_samples: tuple[BrineSample, ...]
    rejected: tuple[RejectedRecord, ...]
    shard_count: int
    cutoff_solar_ts: int | None
    payload_digest: str


@dataclass(frozen=True)
class ShardPartition:
    """Deterministic shard assignment holding sorted observations."""

    shard_id: int
    samples: tuple[BrineSample, ...]
    pond_ids: tuple[str, ...]
    total_weight: float
