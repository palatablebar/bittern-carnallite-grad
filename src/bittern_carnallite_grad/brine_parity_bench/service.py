"""Six-mode numerical parity verification, fault replay, and memory benchmarking."""

from __future__ import annotations

import math
import random
import time
import tracemalloc
from decimal import Decimal
from typing import Sequence

from ..brine_pond_ingest.contracts import BrineSample, IngestPolicy
from ..brine_pond_ingest.service import BrinePondIngestService
from ..carnallite_accum.contracts import AccumulatorConfig, GenerationFenceError, ModelWeightsState
from ..carnallite_accum.service import CarnalliteAccumService
from ..evap_shard_sum.service import EvapShardSumService
from ..halite_drift_guard.contracts import DriftStateSnapshot
from ..halite_drift_guard.service import HaliteDriftGuardService
from ..pond_ledger_wal.contracts import ConcurrencyConflictError, IdempotencyConflictError
from ..pond_ledger_wal.service import PondLedgerWalService
from ..salinity_shift_norm.contracts import NormSnapshot
from ..salinity_shift_norm.service import SalinityShiftNormService
from .contracts import BenchMetrics, FaultReplayReport, ModeOutcome, ParityReport


def generate_synthetic_pond_samples(
    count: int = 24,
    seed: int = 42,
    base_ts: int = 1_710_000_000,
    salinity_offset: float = 0.0,
) -> tuple[BrineSample, ...]:
    """Generate deterministic solar evaporation pond telemetry records."""
    rng = random.Random(seed)
    ponds = ("pond-e01", "pond-e02", "pond-w01", "pond-w02", "pond-n01", "pond-s01")
    out: list[BrineSample] = []
    for idx in range(count):
        baume_base = round(29.2 + rng.uniform(-1.4, 2.1), 4)
        mg_k = round(15.5 + rng.uniform(-2.8, 3.6), 4)
        depth = round(24.0 + rng.uniform(-6.0, 9.0), 3)
        wind = round(4.2 + rng.uniform(-1.8, 2.7), 3)
        yield_rate = round(
            0.22 + 0.035 * (baume_base - 29.2) + 0.014 * (mg_k - 15.5)
            - 0.004 * (depth - 24.0) + 0.012 * (wind - 4.2) + rng.uniform(-0.01, 0.01),
            6,
        )
        out.append(
            BrineSample(
                f"s-{idx:04d}",
                ponds[idx % len(ponds)],
                base_ts + (idx % 12) * 3600,
                baume_base + salinity_offset,
                mg_k,
                depth,
                wind,
                yield_rate,
                False,
                round(rng.uniform(0.6, 1.8), 3),
            )
        )
    return tuple(out)


class BrineParityBenchService:
    """Runs 6-mode invariance checks, fault replay, and O(N) memory benchmarks."""

    def __init__(self, shard_count: int = 4) -> None:
        self._shard_count = shard_count

    def _run_mode(self, mode: str, raw: Sequence[BrineSample], snap: NormSnapshot, micro: int = 3) -> ModeOutcome:
        ingest = BrinePondIngestService(self._shard_count)
        norm = SalinityShiftNormService()
        reducer = EvapShardSumService()
        accum = CarnalliteAccumService(AccumulatorConfig())
        accum.set_baseline_version(snap.baseline_version, generation=0)

        filtered = ingest.filter_and_sort(raw, IngestPolicy(shard_count=self._shard_count))
        if mode == "sharded":
            parts = ingest.partition_shards(filtered, shard_count=self._shard_count)
            reds = [
                reducer.reduce_shard(p.shard_id, norm.transform(p.samples, snap), snap.baseline_version)
                for p in parts
            ]
        else:
            scaled = norm.transform(filtered.valid_samples, snap)
            step = 1 if mode == "single" else (max(1, micro) if mode == "micro" else max(1, len(scaled)))
            reds = [
                reducer.reduce_shard(i, scaled[i : i + step], snap.baseline_version)
                for i in range(0, len(scaled), step)
            ]
        merged = reducer.merge_reductions(reds, baseline_version=snap.baseline_version)
        accum.stage_reduction(merged, expected_generation=0, expected_baseline_version=snap.baseline_version)
        res = accum.commit_step(expected_generation=0, expected_baseline_version=snap.baseline_version)
        return ModeOutcome(
            mode=mode,
            sample_count=merged.sample_count,
            reduction_digest=merged.reduction_digest,
            weights=tuple(str(w) for w in res.state.weights),
            bias=str(res.state.bias),
            grad_norm=str(res.clipped_grad_norm),
        )

    def run_six_mode_parity(
        self,
        samples: Sequence[BrineSample] | None = None,
        micro_size: int = 3,
        seed: int = 99,
    ) -> ParityReport:
        """Compare single, micro, full, shuffled, sharded, and padded execution modes."""
        base = tuple(samples) if samples is not None else generate_synthetic_pond_samples(24, seed=seed)
        filtered = BrinePondIngestService(self._shard_count).filter_and_sort(base, IngestPolicy(shard_count=self._shard_count))
        snap = SalinityShiftNormService().fit_snapshot(filtered.valid_samples, baseline_version=1)

        rng = random.Random(seed + 7)
        shuffled = list(base)
        rng.shuffle(shuffled)
        padded = list(base) + [
            BrineSample("pad-dry-1", "pond-dry", 1_710_000_100, 30.0, 15.0, 20.0, 4.0, 0.2, True, 1.0),
            BrineSample("pad-nan-1", "pond-e01", 1_710_000_200, float("nan"), 15.0, 20.0, 4.0, 0.2, False, 1.0),
            BrineSample("pad-inf-1", "pond-e02", 1_710_000_300, 30.0, float("inf"), 20.0, 4.0, 0.2, False, 1.0),
            BrineSample("pad-zero-1", "pond-w01", 1_710_000_400, 30.0, 15.0, 20.0, 4.0, 0.2, False, 0.0),
        ]
        rng.shuffle(padded)

        outcomes = tuple(
            self._run_mode(m, data, snap, micro=micro_size)
            for m, data in (
                ("single", base),
                ("micro", base),
                ("full", base),
                ("shuffled", shuffled),
                ("sharded", base),
                ("padded", padded),
            )
        )
        ref = outcomes[2]
        ref_w, ref_b = [Decimal(w) for w in ref.weights], Decimal(ref.bias)
        max_wd = max(float(abs(Decimal(w) - rw)) for o in outcomes for w, rw in zip(o.weights, ref_w))
        max_bd = max(float(abs(Decimal(o.bias) - ref_b)) for o in outcomes)
        exact = all(o.reduction_digest == ref.reduction_digest and o.weights == ref.weights and o.bias == ref.bias for o in outcomes)
        return ParityReport(exact, max_wd, max_bd, ref.reduction_digest, outcomes)

    def run_fault_replay(self, samples: Sequence[BrineSample] | None = None) -> FaultReplayReport:
        """Execute parity, concurrency, idempotency, retraction, and rollback fault checks."""
        base = tuple(samples) if samples is not None else generate_synthetic_pond_samples(18, seed=13)
        parity = self.run_six_mode_parity(base)
        ledger = PondLedgerWalService(":memory:")
        norm, reducer, accum, drift = (
            SalinityShiftNormService(),
            EvapShardSumService(),
            CarnalliteAccumService(),
            HaliteDriftGuardService(),
        )
        try:
            def _commit_chunk(chunk: Sequence[BrineSample], ver: int, gen: int, key: str):
                sn = norm.fit_snapshot(chunk, baseline_version=ver)
                accum.set_baseline_version(ver, generation=gen)
                drift.set_baseline_version(ver)
                sc = norm.transform(chunk, sn)
                rd = reducer.reduce_shard(0, sc, baseline_version=ver)
                mg = reducer.merge_reductions([rd], baseline_version=ver)
                accum.stage_reduction(mg, expected_generation=gen, expected_baseline_version=ver)
                st = accum.commit_step(expected_generation=gen, expected_baseline_version=ver, next_generation=gen + 1)
                drift.evaluate_batch(sc, [rd], baseline_version=ver)
                rc = ledger.commit_revision(
                    batch_key=key, payload_hash=mg.reduction_digest, expected_generation=gen, baseline_version=ver,
                    weights_state=st.state.to_dict(), anchor_snapshot=sn.to_dict(),
                    drift_state=drift.snapshot_state().to_dict(), ledger_entries=[c.to_dict() for c in mg.contributions],
                )
                return sn, sc, mg, st, rc

            sn1, sc1, mg1, st1, c1 = _commit_chunk(base[:9], 1, 0, "fault-b1")
            optimistic_ok = False
            try:
                ledger.commit_revision(
                    batch_key="fault-stale", payload_hash="x", expected_generation=0, baseline_version=1,
                    weights_state=st1.state.to_dict(), anchor_snapshot=sn1.to_dict(), drift_state=drift.snapshot_state().to_dict(),
                )
            except ConcurrencyConflictError:
                optimistic_ok = True

            replay = ledger.commit_revision(
                batch_key="fault-b1", payload_hash=mg1.reduction_digest, expected_generation=1, baseline_version=1,
                weights_state=st1.state.to_dict(), anchor_snapshot=sn1.to_dict(), drift_state=drift.snapshot_state().to_dict(),
            )
            idempotency_ok = False
            try:
                ledger.commit_revision(
                    batch_key="fault-b1", payload_hash="tampered", expected_generation=1, baseline_version=1,
                    weights_state=st1.state.to_dict(), anchor_snapshot=sn1.to_dict(), drift_state=drift.snapshot_state().to_dict(),
                )
            except IdempotencyConflictError:
                idempotency_ok = replay.idempotent_replay

            target_pond = base[0].pond_id
            retracted = reducer.retract_pond(mg1, target_pond)
            direct_red = reducer.merge_reductions(
                [reducer.reduce_shard(0, [o for o in sc1 if o.pond_id != target_pond], baseline_version=1)], 1
            )
            retraction_ok = retracted.reduction_digest == direct_red.reduction_digest

            _, _, mg2, _, _ = _commit_chunk(base[9:], 2, 1, "fault-b2")
            restored, fenced_gen = ledger.rollback_to_revision(c1.revision.revision_id, expected_generation=2)
            norm.rollback_to_version(restored.baseline_version)
            reducer.reset_for_version(restored.baseline_version)
            rw = ModelWeightsState.from_dict(restored.weights_state)
            accum.reset_to_state(ModelWeightsState(rw.weights, rw.bias, rw.step, fenced_gen, restored.baseline_version))
            drift.rollback_to_snapshot(DriftStateSnapshot.from_dict(restored.drift_state))

            stale_fenced = False
            try:
                accum.stage_reduction(mg2, expected_generation=2, expected_baseline_version=2)
            except GenerationFenceError:
                stale_fenced = True
            rollback_ok = stale_fenced and fenced_gen == 3 and norm.active_version == 1 and drift.baseline_version == 1
        finally:
            ledger.close()

        passed = all((parity.all_modes_exact, optimistic_ok, idempotency_ok, retraction_ok, rollback_ok))
        return FaultReplayReport(
            passed, parity.all_modes_exact, optimistic_ok, idempotency_ok, retraction_ok, rollback_ok,
            {"max_weight_delta": parity.max_weight_delta, "reference_digest": parity.reference_digest},
        )

    def run_memory_latency_bench(self, items: int = 240, batches: int = 8, seed: int = 17) -> BenchMetrics:
        """Measure streaming O(N) memory footprint and P95 per-batch latency."""
        if items <= 0 or batches <= 0:
            raise ValueError("items and batches must be positive")
        samples = generate_synthetic_pond_samples(count=items, seed=seed)
        batch_size = max(1, math.ceil(items / batches))
        ingest, norm, reducer, accum = (
            BrinePondIngestService(self._shard_count),
            SalinityShiftNormService(),
            EvapShardSumService(),
            CarnalliteAccumService(),
        )
        snap = norm.fit_snapshot(ingest.filter_and_sort(samples[:batch_size]).valid_samples, baseline_version=1)
        accum.set_baseline_version(1, generation=0)

        latencies: list[float] = []
        tracemalloc.start()
        t0, gen = time.perf_counter(), 0
        try:
            for offset in range(0, len(samples), batch_size):
                b0 = time.perf_counter()
                filt = ingest.filter_and_sort(samples[offset : offset + batch_size])
                sc = norm.transform(filt.valid_samples, snapshot=snap)
                rd = reducer.reduce_shard(0, sc, baseline_version=1, retain_contributions=False)
                mg = reducer.merge_reductions([rd], baseline_version=1)
                accum.stage_reduction(mg, expected_generation=gen, expected_baseline_version=1)
                accum.commit_step(expected_generation=gen, expected_baseline_version=1)
                gen += 1
                latencies.append((time.perf_counter() - b0) * 1000.0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        latencies.sort()
        p95 = latencies[min(len(latencies) - 1, int(math.ceil(0.95 * len(latencies))) - 1)]
        return BenchMetrics(items, len(latencies), elapsed_ms, items / max(elapsed_ms / 1000.0, 1e-6), p95, peak_bytes / 1024.0, peak_bytes / items)
