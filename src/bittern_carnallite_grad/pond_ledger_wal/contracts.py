"""Data contracts and exception types for SQLite WAL pond ledger."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class ConcurrencyConflictError(RuntimeError):
    """Raised when a commit or rollback fails optimistic generation fencing."""


class IdempotencyConflictError(ValueError):
    """Raised when a reused batch_key carries a conflicting payload hash."""


@dataclass(frozen=True)
class PondRevision:
    """Persisted checkpoint row inside the pond_revisions WAL table."""

    revision_id: int
    generation: int
    baseline_version: int
    batch_key: str
    payload_hash: str
    weights_state: dict[str, Any]
    anchor_snapshot: dict[str, Any]
    drift_state: dict[str, Any]
    status: str
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize revision into plain JSON-compatible dictionary."""
        return {
            "revision_id": self.revision_id,
            "generation": self.generation,
            "baseline_version": self.baseline_version,
            "batch_key": self.batch_key,
            "payload_hash": self.payload_hash,
            "weights_state": self.weights_state,
            "anchor_snapshot": self.anchor_snapshot,
            "drift_state": self.drift_state,
            "status": self.status,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class CommitReceipt:
    """Result returned after committing or replaying a versioned pond batch."""

    revision: PondRevision
    idempotent_replay: bool
    active_generation: int


@dataclass(frozen=True)
class WithdrawalReceipt:
    """Audit record returned after retracting a pond from active ledger rows."""

    withdrawal_id: int
    pond_id: str
    batch_key: str
    reason: str
    retracted_entries: int
    new_generation: int
    retracted_at: str
