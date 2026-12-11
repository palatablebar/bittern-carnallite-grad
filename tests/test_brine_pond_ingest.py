"""Unit tests for brine_pond_ingest filtering, masking, cutoffs, and sharding."""

from __future__ import annotations

import random
import unittest

from bittern_carnallite_grad.brine_pond_ingest import (
    BrinePondIngestService,
    BrineSample,
    IngestPolicy,
    compute_canonical_digest,
    route_deterministic_shard,
)


def _sample(
    sid: str,
    pond: str = "pond-e01",
    ts: int = 1000,
    baume: float = 29.5,
    mg_k: float = 15.0,
    depth: float = 22.0,
    wind: float = 4.0,
    rate: float = 0.24,
    dry: bool = False,
    weight: float = 1.0,
) -> BrineSample:
    return BrineSample(sid, pond, ts, baume, mg_k, depth, wind, rate, dry, weight)


class TestBrinePondIngest(unittest.TestCase):
    """Tests for ingestion validation, causal cutoffs, and deterministic sharding."""

    def setUp(self) -> None:
        self.svc = BrinePondIngestService(default_shard_count=4)

    def test_causal_solar_day_cutoff_blocks_future_samples(self) -> None:
        samples = [
            _sample("s1", ts=1000),
            _sample("s2", ts=1500),
            _sample("s3", ts=1501),
            _sample("s4", ts=2000),
        ]
        batch = self.svc.filter_and_sort(samples, IngestPolicy(cutoff_solar_ts=1500, shard_count=4))
        self.assertEqual([s.sample_id for s in batch.valid_samples], ["s1", "s2"])
        reasons = self.svc.summarize_rejections(batch)
        self.assertEqual(reasons.get("future_solar_cutoff"), 2)

    def test_dry_pan_mask_and_non_finite_sentinels_excluded(self) -> None:
        samples = [
            _sample("ok-1", baume=30.1),
            _sample("dry-1", dry=True),
            _sample("nan-1", baume=float("nan")),
            _sample("inf-1", mg_k=float("inf")),
            _sample("neg-inf", wind=float("-inf")),
            _sample("zero-w", weight=0.0),
        ]
        batch = self.svc.filter_and_sort(samples)
        self.assertEqual([s.sample_id for s in batch.valid_samples], ["ok-1"])
        counts = self.svc.summarize_rejections(batch)
        self.assertEqual(counts["dry_pan_masked"], 1)
        self.assertEqual(counts["non_finite_value"], 3)
        self.assertEqual(counts["non_positive_weight"], 1)

    def test_canonical_sort_and_digest_order_invariant(self) -> None:
        base = [_sample(f"s-{i:02d}", pond=f"pond-{i % 3}", ts=1000 + i) for i in range(12)]
        shuffled = list(base)
        random.Random(7).shuffle(shuffled)
        b1 = self.svc.filter_and_sort(base)
        b2 = self.svc.filter_and_sort(shuffled)
        self.assertEqual(b1.valid_samples, b2.valid_samples)
        self.assertEqual(b1.payload_digest, b2.payload_digest)
        self.assertEqual(compute_canonical_digest(base), compute_canonical_digest(shuffled))

    def test_deterministic_shard_routing_independent_of_arrival(self) -> None:
        base = [_sample(f"obs-{i:02d}", pond=f"pond-{i % 4}") for i in range(16)]
        rev = list(reversed(base))
        p1 = self.svc.partition_shards(self.svc.filter_and_sort(base), shard_count=4)
        p2 = self.svc.partition_shards(self.svc.filter_and_sort(rev), shard_count=4)
        self.assertEqual(p1, p2)
        total = sum(len(part.samples) for part in p1)
        self.assertEqual(total, 16)
        for part in p1:
            for obs in part.samples:
                self.assertEqual(route_deterministic_shard(obs.pond_id, obs.sample_id, 4), part.shard_id)

    def test_duplicate_sample_ids_rejected_deterministically(self) -> None:
        samples = [
            _sample("dup-1", pond="pond-a", ts=100, baume=29.0),
            _sample("dup-1", pond="pond-b", ts=101, baume=31.0),
            _sample("uniq-2", pond="pond-a", ts=102, baume=30.0),
        ]
        batch = self.svc.filter_and_sort(samples, IngestPolicy(deduplicate_ids=True))
        self.assertEqual([s.sample_id for s in batch.valid_samples], ["dup-1", "uniq-2"])
        self.assertEqual(batch.valid_samples[0].pond_id, "pond-a")
        self.assertEqual(self.svc.summarize_rejections(batch)["duplicate_sample_id"], 1)

    def test_invalid_shard_count_and_serialization_roundtrip(self) -> None:
        with self.assertRaises(ValueError):
            route_deterministic_shard("pond-a", "s1", 0)
        with self.assertRaises(ValueError):
            BrinePondIngestService(default_shard_count=0)
        orig = _sample("rt-1", pond="pond-w02", ts=12345, weight=1.25)
        self.assertEqual(BrineSample.from_dict(orig.to_dict()), orig)


if __name__ == "__main__":
    unittest.main()
