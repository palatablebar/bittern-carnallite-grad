"""Canonical sorted-key high-precision compensated shard reduction engine."""

from .contracts import (
    MergedReduction,
    SampleContribution,
    ShardReduction,
)
from .service import (
    EvapShardSumService,
    compensated_decimal_sum,
)

__all__ = [
    "MergedReduction",
    "SampleContribution",
    "ShardReduction",
    "EvapShardSumService",
    "compensated_decimal_sum",
]
