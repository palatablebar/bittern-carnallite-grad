"""Bittern carnallite crystallization micro-batch gradient alignment package."""

from .brine_parity_bench import BrineParityBenchService, generate_synthetic_pond_samples
from .brine_pond_ingest import BrinePondIngestService, BrineSample, IngestPolicy
from .carnallite_accum import CarnalliteAccumService, GenerationFenceError
from .evap_shard_sum import EvapShardSumService
from .halite_drift_guard import HaliteDriftGuardService
from .pipeline import BitternGradPipeline, PipelineConfig
from .pond_ledger_wal import (
    ConcurrencyConflictError,
    IdempotencyConflictError,
    PondLedgerWalService,
)
from .salinity_shift_norm import SalinityShiftNormService

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BitternGradPipeline",
    "PipelineConfig",
    "BrinePondIngestService",
    "BrineSample",
    "IngestPolicy",
    "SalinityShiftNormService",
    "EvapShardSumService",
    "CarnalliteAccumService",
    "GenerationFenceError",
    "HaliteDriftGuardService",
    "PondLedgerWalService",
    "ConcurrencyConflictError",
    "IdempotencyConflictError",
    "BrineParityBenchService",
    "generate_synthetic_pond_samples",
]
