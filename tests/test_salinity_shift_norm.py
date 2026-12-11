"""Unit tests for salinity_shift_norm trimmed-anchor shift invariance."""

from __future__ import annotations

import unittest
from decimal import Decimal

from bittern_carnallite_grad.brine_pond_ingest import BrineSample
from bittern_carnallite_grad.salinity_shift_norm import (
    NormConfig,
    NormSnapshot,
    SalinityShiftNormService,
)


def _make_series(offset: float = 0.0, constant_depth: bool = False) -> list[BrineSample]:
    rows = [
        (28.5, 14.0, 20.0, 3.2, 0.20, 1.0),
        (29.0, 15.2, 22.0, 4.1, 0.23, 1.2),
        (29.8, 16.4, 25.0, 4.9, 0.27, 0.8),
        (30.4, 17.0, 27.0, 5.4, 0.30, 1.5),
        (31.2, 18.1, 29.0, 6.0, 0.34, 1.0),
    ]
    out: list[BrineSample] = []
    for idx, (baume, mg_k, depth, wind, rate, weight) in enumerate(rows):
        out.append(
            BrineSample(
                sample_id=f"n-{idx:02d}",
                pond_id=f"pond-{idx % 2}",
                solar_day_ts=1000 + idx * 60,
                baume_density=baume + offset,
                mg_k_ratio=mg_k + offset,
                brine_depth_cm=25.0 if constant_depth else depth,
                wind_evap_index=wind,
                carnallite_yield_rate=rate,
                weight=weight,
            )
        )
    return out


class TestSalinityShiftNorm(unittest.TestCase):
    """Tests for shift-invariant centering, zero-variance, empty ponds, and rollback."""

    def test_large_offset_shift_invariance_prevents_cancellation(self) -> None:
        svc_a = SalinityShiftNormService(NormConfig(trim_fraction=0.2, decimal_precision=30))
        svc_b = SalinityShiftNormService(NormConfig(trim_fraction=0.2, decimal_precision=30))

        base = _make_series(offset=0.0)
        shifted = _make_series(offset=1_000_000_000.0)

        snap_a = svc_a.fit_snapshot(base, baseline_version=1)
        snap_b = svc_b.fit_snapshot(shifted, baseline_version=1)

        for var_a, var_b in zip(snap_a.variances, snap_b.variances):
            self.assertLess(abs(var_a - var_b), Decimal("1e-18"))
        for sc_a, sc_b in zip(snap_a.scales, snap_b.scales):
            self.assertLess(abs(sc_a - sc_b), Decimal("1e-18"))

        obs_a = svc_a.transform(base, snap_a)
        obs_b = svc_b.transform(shifted, snap_b)
        for row_a, row_b in zip(obs_a, obs_b):
            for fa, fb in zip(row_a.scaled_features, row_b.scaled_features):
                self.assertLess(abs(fa - fb), Decimal("1e-18"))

    def test_zero_variance_feature_guard_outputs_zero_without_nan(self) -> None:
        svc = SalinityShiftNormService()
        samples = _make_series(constant_depth=True)
        snap = svc.fit_snapshot(samples, baseline_version=1)
        self.assertTrue(snap.zero_variance_flags[2])
        self.assertEqual(snap.scales[2], Decimal("1"))
        scaled = svc.transform(samples, snap)
        for obs in scaled:
            self.assertEqual(obs.scaled_features[2], Decimal("0"))

    def test_empty_pond_batch_handled_safely(self) -> None:
        svc = SalinityShiftNormService()
        snap = svc.fit_snapshot([], baseline_version=1)
        self.assertTrue(snap.is_empty)
        self.assertEqual(snap.sample_count, 0)
        self.assertEqual(svc.transform([], snap), ())

    def test_order_invariance_of_fit_and_transform(self) -> None:
        svc1 = SalinityShiftNormService()
        svc2 = SalinityShiftNormService()
        fwd = _make_series()
        rev = list(reversed(fwd))
        snap1 = svc1.fit_snapshot(fwd, baseline_version=1)
        snap2 = svc2.fit_snapshot(rev, baseline_version=1)
        self.assertEqual(snap1, snap2)
        self.assertEqual(svc1.transform(fwd, snap1), svc2.transform(rev, snap2))

    def test_rollback_restores_baseline_version_and_drops_future_snapshots(self) -> None:
        svc = SalinityShiftNormService()
        snap1 = svc.fit_snapshot(_make_series(offset=0.0), baseline_version=1)
        svc.fit_snapshot(_make_series(offset=500.0), baseline_version=2)
        self.assertEqual(svc.active_version, 2)
        restored = svc.rollback_to_version(1)
        self.assertEqual(restored, snap1)
        self.assertEqual(svc.active_version, 1)
        with self.assertRaises(KeyError):
            svc.rollback_to_version(2)

    def test_snapshot_dict_roundtrip_exact(self) -> None:
        svc = SalinityShiftNormService()
        snap = svc.fit_snapshot(_make_series(), baseline_version=3)
        rebuilt = NormSnapshot.from_dict(snap.to_dict())
        self.assertEqual(rebuilt, snap)


if __name__ == "__main__":
    unittest.main()
