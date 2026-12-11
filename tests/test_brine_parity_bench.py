"""Unit tests for brine_parity_bench 6-mode parity, fault-replay, and O(N) bench."""

from __future__ import annotations

import unittest

from bittern_carnallite_grad.brine_parity_bench import (
    BrineParityBenchService,
    generate_synthetic_pond_samples,
)
from bittern_carnallite_grad.pipeline import BitternGradPipeline, PipelineConfig
from bittern_carnallite_grad.pond_ledger_wal import ConcurrencyConflictError


class TestBrineParityBench(unittest.TestCase):
    """Tests for 6-mode parity, fault replay, memory benchmark, and pipeline rollback."""

    def setUp(self) -> None:
        self.bench = BrineParityBenchService(shard_count=4)

    def test_six_mode_parity_exact_across_all_modes(self) -> None:
        samples = generate_synthetic_pond_samples(count=20, seed=77)
        report = self.bench.run_six_mode_parity(samples=samples, micro_size=3, seed=77)
        self.assertTrue(report.all_modes_exact)
        self.assertEqual(report.max_weight_delta, 0.0)
        self.assertEqual(report.max_bias_delta, 0.0)
        mode_names = [m.mode for m in report.modes]
        self.assertEqual(mode_names, ["single", "micro", "full", "shuffled", "sharded", "padded"])

    def test_six_mode_parity_holds_under_large_salinity_offset(self) -> None:
        shifted = generate_synthetic_pond_samples(count=18, seed=55, salinity_offset=1e8)
        report = self.bench.run_six_mode_parity(samples=shifted, micro_size=4, seed=55)
        self.assertTrue(report.all_modes_exact)
        self.assertEqual(report.max_weight_delta, 0.0)

    def test_fault_replay_passes_all_invariance_and_fencing_checks(self) -> None:
        samples = generate_synthetic_pond_samples(count=18, seed=19)
        report = self.bench.run_fault_replay(samples=samples)
        self.assertTrue(report.passed)
        self.assertTrue(report.six_mode_parity_ok)
        self.assertTrue(report.optimistic_concurrency_ok)
        self.assertTrue(report.idempotency_conflict_ok)
        self.assertTrue(report.retraction_exact_ok)
        self.assertTrue(report.rollback_fencing_ok)

    def test_memory_latency_bench_reports_positive_bounded_metrics(self) -> None:
        metrics = self.bench.run_memory_latency_bench(items=120, batches=6, seed=3)
        self.assertEqual(metrics.total_items, 120)
        self.assertEqual(metrics.batch_count, 6)
        self.assertGreater(metrics.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(metrics.p95_latency_ms, 0.0)
        self.assertGreater(metrics.peak_memory_kib, 0.0)
        self.assertLess(metrics.peak_memory_kib, 4096.0)

    def test_pipeline_end_to_end_rollback_and_withdrawal_fencing(self) -> None:
        pipe = BitternGradPipeline(PipelineConfig(db_path=":memory:"))
        try:
            samples = generate_synthetic_pond_samples(count=16, seed=9)
            r1 = pipe.submit_batch(batch_key="p-b1", samples=samples[:8], expected_generation=0, recalibrate_baseline=True)
            r2 = pipe.submit_batch(batch_key="p-b2", samples=samples[8:], expected_generation=r1["generation"], recalibrate_baseline=True)
            self.assertEqual(r2["baseline_version"], 2)

            w_res = pipe.withdraw_pond(
                pond_id=samples[0].pond_id, batch_key="p-b1", reason="late-halite", expected_generation=r2["generation"]
            )
            self.assertEqual(w_res["new_generation"], 3)

            rb = pipe.rollback(target_revision_id=r1["revision_id"], expected_generation=3)
            self.assertEqual(rb["fenced_generation"], 4)
            self.assertEqual(rb["baseline_version"], 1)
            self.assertEqual(pipe.status()["active_generation"], 4)
            with self.assertRaises(ConcurrencyConflictError):
                pipe.submit_batch(batch_key="p-stale", samples=samples[:4], expected_generation=2)
        finally:
            pipe.close()

    def test_invalid_bench_arguments_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.bench.run_memory_latency_bench(items=0, batches=4)
        with self.assertRaises(ValueError):
            self.bench.run_memory_latency_bench(items=10, batches=0)


if __name__ == "__main__":
    unittest.main()
