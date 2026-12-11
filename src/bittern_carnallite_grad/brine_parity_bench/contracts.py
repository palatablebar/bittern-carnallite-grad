"""Contracts for parity audits, fault replay, and memory/latency benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModeOutcome:
    """Numerical output captured from a single execution mode."""

    mode: str
    sample_count: int
    reduction_digest: str
    weights: tuple[str, ...]
    bias: str
    grad_norm: str


@dataclass(frozen=True)
class ParityReport:
    """Comparison across single, micro, full, shuffled, sharded, and padded modes."""

    all_modes_exact: bool
    max_weight_delta: float
    max_bias_delta: float
    reference_digest: str
    modes: tuple[ModeOutcome, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize parity report to plain JSON dictionary."""
        return {
            "all_modes_exact": self.all_modes_exact,
            "max_weight_delta": self.max_weight_delta,
            "max_bias_delta": self.max_bias_delta,
            "reference_digest": self.reference_digest,
            "modes": [
                {
                    "mode": m.mode,
                    "sample_count": m.sample_count,
                    "reduction_digest": m.reduction_digest,
                    "weights": list(m.weights),
                    "bias": m.bias,
                    "grad_norm": m.grad_norm,
                }
                for m in self.modes
            ],
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """Verification summary for parity, concurrency, retraction, and rollback fencing."""

    passed: bool
    six_mode_parity_ok: bool
    optimistic_concurrency_ok: bool
    idempotency_conflict_ok: bool
    retraction_exact_ok: bool
    rollback_fencing_ok: bool
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize fault-replay summary into plain JSON dict."""
        return {
            "passed": self.passed,
            "six_mode_parity_ok": self.six_mode_parity_ok,
            "optimistic_concurrency_ok": self.optimistic_concurrency_ok,
            "idempotency_conflict_ok": self.idempotency_conflict_ok,
            "retraction_exact_ok": self.retraction_exact_ok,
            "rollback_fencing_ok": self.rollback_fencing_ok,
            "details": self.details,
        }


@dataclass(frozen=True)
class BenchMetrics:
    """Throughput, latency, and tracemalloc peak memory telemetry."""

    total_items: int
    batch_count: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_latency_ms: float
    peak_memory_kib: float
    bytes_per_item: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark metrics into JSON dictionary."""
        return {
            "total_items": self.total_items,
            "batch_count": self.batch_count,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "p95_latency_ms": round(self.p95_latency_ms, 3),
            "peak_memory_kib": round(self.peak_memory_kib, 2),
            "bytes_per_item": round(self.bytes_per_item, 2),
        }
