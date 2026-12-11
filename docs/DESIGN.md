# Architecture Design: Bittern Carnallite Grad

## System Overview

Solar saltworks operate dozens of interconnected evaporation and carnallite crystallization ponds. Telemetry arrives asynchronously across pond clusters with varying micro-batch sizes, dry-pan padding records, occasional sensor non-finite spikes, seasonal salinity baseline offsets, and late lab rejections when halite contamination invalidates a pond harvest.

`bittern_carnallite_grad` guarantees deterministic, order-invariant, and batch-size-invariant parameter updates backed by a fenced SQLite WAL revision ledger.

## Module Dependency Graph

All seven subpackages follow a strict directed acyclic graph:

- `brine_pond_ingest` (no internal dependencies)
- `pond_ledger_wal` (no internal dependencies)
- `salinity_shift_norm` -> `brine_pond_ingest`
- `evap_shard_sum` -> `brine_pond_ingest`, `salinity_shift_norm`
- `carnallite_accum` -> `salinity_shift_norm`, `evap_shard_sum`
- `halite_drift_guard` -> `salinity_shift_norm`, `evap_shard_sum`
- `brine_parity_bench` -> all six operational subpackages

Top-level `pipeline.py` orchestrates runtime state transitions and propagates baseline-version updates and rollbacks atomically across `salinity_shift_norm`, `evap_shard_sum`, `carnallite_accum`, `halite_drift_guard`, and `pond_ledger_wal`.

## Numerical Alignment & Invariance Strategy

1. **Canonical Ingestion**: Every record is filtered against the causal `cutoff_solar_ts`, dry-pan masks, positive weight thresholds, and finite value checks before sorting by `(sample_id, pond_id, solar_day_ts)`. Shard routing relies on BLAKE2b digests of `(pond_id, sample_id)` rather than process-salted hashes.
2. **Shift-Invariant Normalization**: Feature centering computes a sorted trimmed anchor in `Decimal(prec=30)` and subtracts that anchor prior to accumulating weighted shifts and squared deviations. This preserves full precision even under large constant salinity offsets and protects zero-variance or empty pond windows from invalid divisions.
3. **Exact Sufficient-Statistic Folding**: Shard reductions compute weighted linear and quadratic sufficient statistics in `Decimal(prec=30)` using residual-compensated summation sorted by canonical sample keys. Single-item, micro-batch, full-batch, shuffled, sharded, and padded runs yield bit-identical reductions and identical proximal L2 gradient updates.
4. **Stabilized Drift & Outlier Quarantine**: Shard consensus weights apply maximum-logit shifting prior to exponentiation to prevent overflow or underflow across arbitrary score ranges. Robust median-deviation scoring quarantines halite-contaminated ponds before consensus drift aggregation.

## Persistence & Concurrency Fencing

`pond_ledger_wal` uses SQLite in WAL mode (`PRAGMA journal_mode=WAL`) with explicit `BEGIN IMMEDIATE` write transactions:

- **Idempotency**: Re-submitting a `batch_key` with an identical canonical payload hash returns the original revision without double-applying gradients. Re-submitting the same `batch_key` with a different hash fails with `IdempotencyConflictError`.
- **Optimistic Concurrency**: Every commit, withdrawal, and rollback validates `expected_generation` against `ledger_fence.active_generation` and rejects stale writers with `ConcurrencyConflictError`.
- **Monotonic Rollback Fencing**: Rolling back to an earlier revision marks newer revisions `ROLLED_BACK`, deactivates their `salinity_ledger` rows, increments `active_generation` monotonically, and resets downstream normalization, reduction, gradient, and drift states so in-flight workers from the superseded branch cannot commit stale updates.

## Phase-2 Extension Hooks

The current release focuses on single-node pure-stdlib execution and leaves clean boundaries for future work:

- **Distributed Shard Transport**: `ShardReduction` and `MergedReduction` already serialize to exact decimal payloads, enabling a future RPC transport adapter without changing reduction math.
- **Nonlinear Phase-Curve Features**: `BrineSample.feature_tuple()` and `FEATURE_NAMES` can be extended with temperature-salinity interaction terms while preserving canonical key sorting.
- **WAL Archival Compaction**: Periodic snapshot compaction of superseded `ROLLED_BACK` rows in `salinity_ledger` can be scheduled externally without altering `PondLedgerWalService` contracts.
