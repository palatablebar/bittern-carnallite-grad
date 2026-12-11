"""Unit tests for carnallite_accum proximal L2 gradient accumulation and fencing."""

from __future__ import annotations

import unittest
from decimal import Decimal

from bittern_carnallite_grad.brine_parity_bench import generate_synthetic_pond_samples
from bittern_carnallite_grad.carnallite_accum import (
    AccumulatorConfig,
    CarnalliteAccumService,
    GenerationFenceError,
    ModelWeightsState,
)
from bittern_carnallite_grad.evap_shard_sum import EvapShardSumService
from bittern_carnallite_grad.salinity_shift_norm import SalinityShiftNormService


class TestCarnalliteAccum(unittest.TestCase):
    """Tests for micro-batch gradient accumulation, clipping, decay, and fencing."""

    def setUp(self) -> None:
        self.samples = generate_synthetic_pond_samples(count=12, seed=5)
        self.norm = SalinityShiftNormService()
        self.snap = self.norm.fit_snapshot(self.samples, baseline_version=1)
        self.scaled = self.norm.transform(self.samples, self.snap)
        self.reducer = EvapShardSumService()

    def test_micro_batch_staging_matches_full_batch_commit(self) -> None:
        full_red = self.reducer.merge_reductions([self.reducer.reduce_shard(0, self.scaled, 1)], 1)
        micro_reds = [
            self.reducer.reduce_shard(i, self.scaled[i : i + 3], 1)
            for i in range(0, len(self.scaled), 3)
        ]

        acc_full = CarnalliteAccumService(AccumulatorConfig())
        acc_full.set_baseline_version(1, generation=0)
        acc_full.stage_reduction(full_red, expected_generation=0, expected_baseline_version=1)
        res_full = acc_full.commit_step(expected_generation=0, expected_baseline_version=1)

        acc_micro = CarnalliteAccumService(AccumulatorConfig())
        acc_micro.set_baseline_version(1, generation=0)
        for mred in micro_reds:
            acc_micro.stage_reduction(mred, expected_generation=0, expected_baseline_version=1)
        res_micro = acc_micro.commit_step(expected_generation=0, expected_baseline_version=1)

        self.assertEqual(res_full.state.weights, res_micro.state.weights)
        self.assertEqual(res_full.state.bias, res_micro.state.bias)

    def test_proximal_l2_shrinkage_reduces_weight_magnitude(self) -> None:
        red = self.reducer.merge_reductions([self.reducer.reduce_shard(0, self.scaled, 1)], 1)
        acc_no_l2 = CarnalliteAccumService(AccumulatorConfig(proximal_l2=0.0, max_grad_norm=50.0))
        acc_l2 = CarnalliteAccumService(AccumulatorConfig(proximal_l2=2.0, max_grad_norm=50.0))
        for svc in (acc_no_l2, acc_l2):
            svc.set_baseline_version(1, generation=0)
            svc.stage_reduction(red, expected_generation=0, expected_baseline_version=1)
        r0 = acc_no_l2.commit_step(0, 1)
        r1 = acc_l2.commit_step(0, 1)
        norm0 = sum(w * w for w in r0.state.weights)
        norm1 = sum(w * w for w in r1.state.weights)
        self.assertLess(norm1, norm0)

    def test_gradient_norm_clipping_caps_update_norm(self) -> None:
        red = self.reducer.merge_reductions([self.reducer.reduce_shard(0, self.scaled, 1)], 1)
        svc = CarnalliteAccumService(AccumulatorConfig(max_grad_norm=0.02))
        svc.set_baseline_version(1, generation=0)
        svc.stage_reduction(red, expected_generation=0, expected_baseline_version=1)
        res = svc.commit_step(0, 1)
        self.assertTrue(res.was_clipped)
        self.assertEqual(res.clipped_grad_norm, Decimal("0.02"))
        self.assertGreater(res.raw_grad_norm, Decimal("0.02"))

    def test_seasonal_learning_rate_decays_across_steps(self) -> None:
        red = self.reducer.merge_reductions([self.reducer.reduce_shard(0, self.scaled, 1)], 1)
        svc = CarnalliteAccumService(AccumulatorConfig(base_learning_rate=0.1, seasonal_decay=0.5))
        svc.set_baseline_version(1, generation=0)
        svc.stage_reduction(red, 0, 1)
        r1 = svc.commit_step(0, 1)
        svc.stage_reduction(red, 1, 1)
        r2 = svc.commit_step(1, 1)
        self.assertEqual(r1.effective_lr, Decimal("0.1"))
        self.assertLess(r2.effective_lr, r1.effective_lr)

    def test_generation_and_baseline_fencing_rejects_stale_updates(self) -> None:
        red = self.reducer.merge_reductions([self.reducer.reduce_shard(0, self.scaled, 1)], 1)
        svc = CarnalliteAccumService()
        svc.set_baseline_version(1, generation=2)
        with self.assertRaises(GenerationFenceError):
            svc.stage_reduction(red, expected_generation=1, expected_baseline_version=1)
        with self.assertRaises(GenerationFenceError):
            svc.stage_reduction(red, expected_generation=2, expected_baseline_version=2)

    def test_rollback_reset_discards_uncommitted_staged_gradients(self) -> None:
        red = self.reducer.merge_reductions([self.reducer.reduce_shard(0, self.scaled, 1)], 1)
        svc = CarnalliteAccumService()
        svc.set_baseline_version(1, generation=0)
        svc.stage_reduction(red, 0, 1)
        res = svc.commit_step(0, 1)
        saved = ModelWeightsState.from_dict(res.state.to_dict())

        svc.stage_reduction(red, 1, 1)
        self.assertGreater(svc.staged_sample_count, 0)
        svc.reset_to_state(saved)
        self.assertEqual(svc.staged_sample_count, 0)
        self.assertEqual(svc.state, saved)
        self.assertEqual(len(svc.predict(self.scaled)), len(self.scaled))


if __name__ == "__main__":
    unittest.main()
