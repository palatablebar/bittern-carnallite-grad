"""Unit tests for evap_shard_sum canonical compensated summation and retraction."""

from __future__ import annotations

import random
import unittest
from decimal import Context, Decimal

from bittern_carnallite_grad.brine_parity_bench import generate_synthetic_pond_samples
from bittern_carnallite_grad.evap_shard_sum import (
    EvapShardSumService,
    compensated_decimal_sum,
)
from bittern_carnallite_grad.salinity_shift_norm import SalinityShiftNormService


class TestEvapShardSum(unittest.TestCase):
    """Tests for exact compensated reduction, sharding parity, and late retraction."""

    def setUp(self) -> None:
        self.samples = generate_synthetic_pond_samples(count=18, seed=11)
        self.norm = SalinityShiftNormService()
        self.snap = self.norm.fit_snapshot(self.samples, baseline_version=1)
        self.scaled = self.norm.transform(self.samples, self.snap)
        self.svc = EvapShardSumService(decimal_precision=30)

    def test_compensated_decimal_sum_preserves_tiny_terms_with_huge_base(self) -> None:
        ctx = Context(prec=30)
        terms = [Decimal("1e18")] + [Decimal("0.0000000001")] * 1000 + [Decimal("-1e18")]
        total = compensated_decimal_sum(terms, ctx)
        self.assertEqual(total, Decimal("0.0000001"))

    def test_single_micro_and_full_reductions_are_bit_identical(self) -> None:
        full = self.svc.merge_reductions([self.svc.reduce_shard(0, self.scaled, 1)], 1)
        single = self.svc.merge_reductions(
            [self.svc.reduce_shard(i, [obs], 1) for i, obs in enumerate(self.scaled)], 1
        )
        micro = self.svc.merge_reductions(
            [self.svc.reduce_shard(i, self.scaled[i : i + 4], 1) for i in range(0, len(self.scaled), 4)], 1
        )
        self.assertEqual(full.reduction_digest, single.reduction_digest)
        self.assertEqual(full.reduction_digest, micro.reduction_digest)
        self.assertEqual(full.feature_sums, single.feature_sums)
        self.assertEqual(full.gram_flat, micro.gram_flat)

    def test_shuffled_order_and_reversed_shard_merge_exact_match(self) -> None:
        shuffled = list(self.scaled)
        random.Random(31).shuffle(shuffled)
        shards = [
            self.svc.reduce_shard(idx, shuffled[idx::3], 1) for idx in range(3)
        ]
        m_fwd = self.svc.merge_reductions(shards, 1)
        m_rev = self.svc.merge_reductions(list(reversed(shards)), 1)
        m_full = self.svc.merge_reductions([self.svc.reduce_shard(0, self.scaled, 1)], 1)
        self.assertEqual(m_fwd.reduction_digest, m_rev.reduction_digest)
        self.assertEqual(m_fwd.reduction_digest, m_full.reduction_digest)

    def test_streaming_summary_merge_matches_retained_contributions(self) -> None:
        retained = self.svc.merge_reductions([self.svc.reduce_shard(0, self.scaled, 1, True)], 1)
        stream_shards = [
            self.svc.reduce_shard(idx, self.scaled[idx::4], 1, retain_contributions=False)
            for idx in range(4)
        ]
        streamed = self.svc.merge_reductions(stream_shards, 1)
        self.assertEqual(streamed.contributions, ())
        self.assertEqual(streamed.reduction_digest, retained.reduction_digest)
        self.assertEqual(streamed.sample_count, retained.sample_count)

    def test_late_pond_retraction_matches_clean_recompute(self) -> None:
        target_pond = self.scaled[0].pond_id
        merged = self.svc.merge_reductions([self.svc.reduce_shard(0, self.scaled, 1)], 1)
        retracted = self.svc.retract_pond(merged, target_pond)
        remaining = [obs for obs in self.scaled if obs.pond_id != target_pond]
        clean = self.svc.merge_reductions([self.svc.reduce_shard(0, remaining, 1)], 1)
        self.assertIn(target_pond, retracted.retracted_ponds)
        self.assertEqual(retracted.reduction_digest, clean.reduction_digest)
        self.assertEqual(retracted.weight_sum, clean.weight_sum)
        self.assertEqual(retracted.gram_flat, clean.gram_flat)

    def test_empty_merge_and_version_reset(self) -> None:
        empty = self.svc.merge_reductions([], baseline_version=2)
        self.assertEqual(empty.sample_count, 0)
        self.assertEqual(empty.weight_sum, Decimal("0"))
        self.svc.reset_for_version(1)
        self.assertEqual(self.svc.active_version, 1)


if __name__ == "__main__":
    unittest.main()
