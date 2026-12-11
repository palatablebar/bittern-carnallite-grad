"""Multi-pond solar evaporation telemetry ingestion and deterministic routing."""

from .contracts import (
    FEATURE_NAMES,
    BrineSample,
    FilteredBatch,
    IngestPolicy,
    RejectedRecord,
    ShardPartition,
)
from .service import (
    BrinePondIngestService,
    compute_canonical_digest,
    route_deterministic_shard,
)

__all__ = [
    "FEATURE_NAMES",
    "BrineSample",
    "FilteredBatch",
    "IngestPolicy",
    "RejectedRecord",
    "ShardPartition",
    "BrinePondIngestService",
    "compute_canonical_digest",
    "route_deterministic_shard",
]
