"""Data contracts for halite contamination drift guarding and pond quarantine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DriftConfig:
    """Thresholds for halite drift alerts, quarantine, and shard weight scaling."""

    drift_threshold: float = 0.45
    quarantine_z_threshold: float = 3.25
    logit_temperature: float = 1.0
    mad_floor: float = 0.25


@dataclass(frozen=True)
class PondHealthScore:
    """Diagnostic health metrics for a single evaporation pond."""

    pond_id: str
    sample_count: int
    deviation_score: float
    raw_logit: float
    normalized_weight: float
    quarantined: bool


@dataclass(frozen=True)
class DriftReport:
    """Evaluation output for one batch under the active baseline version."""

    baseline_version: int
    drift_score: float
    drift_alert: bool
    quarantined_ponds: tuple[str, ...]
    shard_weights: tuple[float, ...]
    pond_scores: tuple[PondHealthScore, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to plain dictionary for API and ledger auditing."""
        return {
            "baseline_version": self.baseline_version,
            "drift_score": self.drift_score,
            "drift_alert": self.drift_alert,
            "quarantined_ponds": list(self.quarantined_ponds),
            "shard_weights": list(self.shard_weights),
            "pond_scores": [
                {
                    "pond_id": item.pond_id,
                    "sample_count": item.sample_count,
                    "deviation_score": item.deviation_score,
                    "normalized_weight": item.normalized_weight,
                    "quarantined": item.quarantined,
                }
                for item in self.pond_scores
            ],
        }


@dataclass(frozen=True)
class DriftStateSnapshot:
    """Serializable drift guard state persisted per ledger revision."""

    baseline_version: int
    quarantined_ponds: tuple[str, ...]
    last_drift_score: float
    evaluated_batches: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize guard state into a plain dict."""
        return {
            "baseline_version": self.baseline_version,
            "quarantined_ponds": list(self.quarantined_ponds),
            "last_drift_score": self.last_drift_score,
            "evaluated_batches": self.evaluated_batches,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "DriftStateSnapshot":
        """Restore guard state from serialized ledger JSON."""
        return cls(
            baseline_version=int(payload["baseline_version"]),
            quarantined_ponds=tuple(sorted(str(p) for p in payload.get("quarantined_ponds", []))),
            last_drift_score=float(payload.get("last_drift_score", 0.0)),
            evaluated_batches=int(payload.get("evaluated_batches", 0)),
        )
