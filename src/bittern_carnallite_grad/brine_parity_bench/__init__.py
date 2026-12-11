"""Six-mode numerical parity checker, fault-replay harness, and memory benchmark."""

from .contracts import (
    BenchMetrics,
    FaultReplayReport,
    ModeOutcome,
    ParityReport,
)
from .service import (
    BrineParityBenchService,
    generate_synthetic_pond_samples,
)

__all__ = [
    "BenchMetrics",
    "FaultReplayReport",
    "ModeOutcome",
    "ParityReport",
    "BrineParityBenchService",
    "generate_synthetic_pond_samples",
]
