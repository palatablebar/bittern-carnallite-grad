"""Unit tests for halite_drift_guard stability, quarantine, and version fencing."""

from __future__ import annotations

import math
import unittest
from decimal import Decimal

from bittern_carnallite_grad.brine_parity_bench import generate_synthetic_pond_samples
from bittern_carnallite_grad.evap_shard_sum import EvapShardSumService
from bittern_carnallite_grad.halite_drift_guard import (
    DriftConfig,
    DriftStateSnapshot,
    HaliteDriftGuardService,
    stabilized_shard_weights,
)
from bittern_carnallite_grad.salinity_shift_norm import (
    SalinityShiftNormService,
    ScaledObservation,
)


class TestHaliteDriftGuard(unittest.TestCase):
    """Tests for overflow-safe weights, halite drift detection, and outlier quarantine."""

    def test_extreme_logits_do_not_overflow_or_underflow(self) -> None:
        huge = stabilized_shard_weights([1000.0, 1002.0, 999.0], temperature=1.0)
        tiny = stabilized_shard_weights([-1000.0, -1001.0, -1002.0], temperature=1.0)
        for weights in (huge, tiny):
            self.assertEqual(len(weights), 3)
            self.assertTrue(all(math.isfinite(w) and 0.0 <= w <= 1.0 for w in weights))
            self.assertAlmostEqual(sum(weights), 1.0, places=12)

    def test_shift_invariance_of_stabilized_shard_weights(self) -> None:
        w1 = stabilized_shard_weights([1.5, -0.5, 0.25])
        w2 = stabilized_shard_weights([1_000_001.5, 999_999.5, 1_000_000.25])
        for a, b in zip(w1, w2):
            self.assertAlmostEqual(a, b, places=12)

    def test_outlier_halite_contaminated_pond_is_quarantined(self) -> None:
        samples = generate_synthetic_pond_samples(count=18, seed=23)
        norm = SalinityShiftNormService()
        snap = norm.fit_snapshot(samples, baseline_version=1)
        scaled = list(norm.transform(samples, snap))
        poisoned = ScaledObservation(
            sample_id="poison-1",
            pond_id="pond-halite-spike",
            solar_day_ts=1_710_099_000,
            scaled_features=(Decimal("9.5"), Decimal("-8.5"), Decimal("0.2"), Decimal("0.1")),
            target_yield=Decimal("0.02"),
            weight=Decimal("1.0"),
            baseline_version=1,
        )
        scaled.append(poisoned)

        reducer = EvapShardSumService()
        shards = [
            reducer.reduce_shard(0, scaled[:-1], 1),
            reducer.reduce_shard(1, [poisoned], 1),
        ]
        guard = HaliteDriftGuardService(DriftConfig(drift_threshold=0.45, quarantine_z_threshold=3.0))
        guard.set_baseline_version(1)
        report = guard.evaluate_batch(scaled, shards, baseline_version=1)
        self.assertTrue(report.drift_alert)
        self.assertIn("pond-halite-spike", report.quarantined_ponds)
        self.assertGreater(report.shard_weights[0], report.shard_weights[1])

    def test_baseline_version_fence_rejects_mismatched_evaluation(self) -> None:
        guard = HaliteDriftGuardService()
        guard.set_baseline_version(2)
        with self.assertRaises(ValueError):
            guard.evaluate_batch([], [], baseline_version=1)

    def test_rollback_restores_clean_quarantine_and_baseline_state(self) -> None:
        guard = HaliteDriftGuardService(DriftConfig(quarantine_z_threshold=2.5))
        guard.set_baseline_version(1)
        clean_snap = guard.snapshot_state()

        bad = ScaledObservation(
            "bad-1", "pond-corrupt", 100, (Decimal("10"), Decimal("10"), Decimal("0"), Decimal("0")),
            Decimal("0.1"), Decimal("1.0"), 1,
        )
        good_rows = [
            ScaledObservation(
                f"g-{i}", f"pond-ok-{i}", 100 + i, (Decimal("0.1"), Decimal("-0.1"), Decimal("0"), Decimal("0")),
                Decimal("0.25"), Decimal("1.0"), 1,
            )
            for i in range(4)
        ]
        guard.evaluate_batch(good_rows + [bad], baseline_version=1)
        self.assertIn("pond-corrupt", guard.quarantined_ponds)

        restored = guard.rollback_to_snapshot(DriftStateSnapshot.from_dict(clean_snap.to_dict()))
        self.assertEqual(restored.quarantined_ponds, ())
        self.assertEqual(guard.quarantined_ponds, ())

    def test_non_finite_logits_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            stabilized_shard_weights([1.0, float("nan")])
        with self.assertRaises(ValueError):
            stabilized_shard_weights([1.0, 2.0], temperature=0.0)


if __name__ == "__main__":
    unittest.main()
