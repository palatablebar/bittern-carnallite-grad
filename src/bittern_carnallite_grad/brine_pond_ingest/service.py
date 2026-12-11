"""Ingestion, causal cutoff filtering, masking, and deterministic shard routing."""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal
from typing import Iterable, Sequence

from .contracts import (
    BrineSample,
    FilteredBatch,
    IngestPolicy,
    RejectedRecord,
    ShardPartition,
)


def _is_valid_finite(sample: BrineSample) -> bool:
    """Verify every numeric telemetry field is finite."""
    values = (
        sample.baume_density,
        sample.mg_k_ratio,
        sample.brine_depth_cm,
        sample.wind_evap_index,
        sample.carnallite_yield_rate,
        sample.weight,
    )
    return all(math.isfinite(val) for val in values)


def _format_decimal_token(value: float) -> str:
    """Convert float into a normalized exact decimal token for hashing."""
    dec = Decimal(str(value)).normalize()
    if dec == 0:
        return "0"
    return format(dec, "f")


def route_deterministic_shard(
    pond_id: str,
    sample_id: str,
    shard_count: int,
) -> int:
    """Map a pond observation onto a deterministic shard index via BLAKE2b."""
    if shard_count <= 0:
        raise ValueError("shard_count must be positive")
    key = f"{pond_id}\x1f{sample_id}".encode("utf-8")
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big") % shard_count


def compute_canonical_digest(samples: Sequence[BrineSample]) -> str:
    """Compute order-independent SHA-256 digest over valid pond samples."""
    ordered = sorted(samples, key=lambda item: item.canonical_key())
    rows = [
        [
            item.sample_id,
            item.pond_id,
            item.solar_day_ts,
            _format_decimal_token(item.baume_density),
            _format_decimal_token(item.mg_k_ratio),
            _format_decimal_token(item.brine_depth_cm),
            _format_decimal_token(item.wind_evap_index),
            _format_decimal_token(item.carnallite_yield_rate),
            _format_decimal_token(item.weight),
        ]
        for item in ordered
    ]
    encoded = json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class BrinePondIngestService:
    """Filters, masks, sorts, and shards solar evaporation pond telemetry."""

    def __init__(self, default_shard_count: int = 4) -> None:
        if default_shard_count <= 0:
            raise ValueError("default_shard_count must be positive")
        self._default_shard_count = default_shard_count

    @property
    def default_shard_count(self) -> int:
        return self._default_shard_count

    def filter_and_sort(
        self,
        samples: Iterable[BrineSample],
        policy: IngestPolicy | None = None,
    ) -> FilteredBatch:
        """Apply dry-pan masks, finite checks, causal cutoffs, and canonical sort."""
        active_policy = policy or IngestPolicy(shard_count=self._default_shard_count)
        if active_policy.shard_count <= 0:
            raise ValueError("policy.shard_count must be positive")

        raw_list = list(samples)
        accepted: list[BrineSample] = []
        rejected: list[RejectedRecord] = []

        # Sort raw inputs first by canonical key so deduplication is order-invariant.
        indexed_raw = sorted(
            raw_list,
            key=lambda item: (item.sample_id, item.pond_id, item.solar_day_ts),
        )
        seen_ids: set[str] = set()

        for sample in indexed_raw:
            reason = self._classify_rejection(sample, active_policy, seen_ids)
            if reason is not None:
                rejected.append(
                    RejectedRecord(
                        sample_id=sample.sample_id,
                        pond_id=sample.pond_id,
                        reason=reason,
                    )
                )
                continue
            if active_policy.deduplicate_ids:
                seen_ids.add(sample.sample_id)
            accepted.append(sample)

        accepted.sort(key=lambda item: item.canonical_key())
        rejected.sort(key=lambda rec: (rec.sample_id, rec.pond_id, rec.reason))
        digest = compute_canonical_digest(accepted)
        return FilteredBatch(
            valid_samples=tuple(accepted),
            rejected=tuple(rejected),
            shard_count=active_policy.shard_count,
            cutoff_solar_ts=active_policy.cutoff_solar_ts,
            payload_digest=digest,
        )

    def _classify_rejection(
        self,
        sample: BrineSample,
        policy: IngestPolicy,
        seen_ids: set[str],
    ) -> str | None:
        """Return rejection reason string or None when the sample is valid."""
        if sample.is_dry_pan:
            return "dry_pan_masked"
        if not _is_valid_finite(sample):
            return "non_finite_value"
        if sample.weight <= policy.min_weight:
            return "non_positive_weight"
        if (
            policy.cutoff_solar_ts is not None
            and sample.solar_day_ts > policy.cutoff_solar_ts
        ):
            return "future_solar_cutoff"
        if policy.deduplicate_ids and sample.sample_id in seen_ids:
            return "duplicate_sample_id"
        return None

    def partition_shards(
        self,
        batch: FilteredBatch,
        shard_count: int | None = None,
    ) -> tuple[ShardPartition, ...]:
        """Partition a filtered batch into deterministic, canonically ordered shards."""
        count = shard_count if shard_count is not None else batch.shard_count
        if count <= 0:
            raise ValueError("shard_count must be positive")

        buckets: dict[int, list[BrineSample]] = {idx: [] for idx in range(count)}
        for sample in batch.valid_samples:
            target = route_deterministic_shard(
                pond_id=sample.pond_id,
                sample_id=sample.sample_id,
                shard_count=count,
            )
            buckets[target].append(sample)

        partitions: list[ShardPartition] = []
        for shard_id in range(count):
            shard_samples = tuple(
                sorted(buckets[shard_id], key=lambda item: item.canonical_key())
            )
            pond_ids = tuple(sorted({item.pond_id for item in shard_samples}))
            weight_sum = sum(
                (Decimal(str(item.weight)) for item in shard_samples),
                Decimal("0"),
            )
            partitions.append(
                ShardPartition(
                    shard_id=shard_id,
                    samples=shard_samples,
                    pond_ids=pond_ids,
                    total_weight=float(weight_sum),
                )
            )
        return tuple(partitions)

    def summarize_rejections(self, batch: FilteredBatch) -> dict[str, int]:
        """Count rejected observations grouped by exclusion reason."""
        counts: dict[str, int] = {}
        for rec in batch.rejected:
            counts[rec.reason] = counts.get(rec.reason, 0) + 1
        return dict(sorted(counts.items()))
