> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Bittern Carnallite Grad

Pure Python 3.11 standard-library engine for solar evaporation bittern pond micro-batch feature reduction, carnallite precipitation rate weight updates, halite contamination drift guarding, and version-fenced SQLite WAL checkpointing.

## Local Python Quickstart

Run the full unit test suite directly with Python 3.11 (zero third-party dependencies):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is installed locally, you can also run:

```bash
PYTHONPATH=src pytest -q
```

Run the built-in CLI workflows:

```bash
PYTHONPATH=src python3 -m bittern_carnallite_grad demo
PYTHONPATH=src python3 -m bittern_carnallite_grad bench --items 240 --batches 8
PYTHONPATH=src python3 -m bittern_carnallite_grad fault-replay
PYTHONPATH=src python3 -m bittern_carnallite_grad serve --host 127.0.0.1 --port 8000
```

## Domain Architecture & Modules

The package models multi-pond solar evaporation crystallizers where brine telemetry (`baume_density`, `mg_k_ratio`, `brine_depth_cm`, `wind_evap_index`) predicts `carnallite_yield_rate`. All seven domain subpackages under `src/bittern_carnallite_grad/` are physically isolated in an acyclic dependency graph:

- `brine_pond_ingest`: Causal solar-day cutoff enforcement, dry-pan padding masks, non-finite sentinel filtering, canonical ordering, and deterministic BLAKE2b shard routing.
- `salinity_shift_norm`: High-precision trimmed-anchor offset centering and scaling resilient to large baseline shifts, zero-variance features, and empty pond windows.
- `evap_shard_sum`: Canonical sorted-key `Decimal(prec=30)` residual-compensated reduction across shards and micro-batches, with exact late-pond retraction.
- `carnallite_accum`: Proximal L2-regularized micro-batch gradient accumulator with L2 norm clipping, seasonal learning-rate decay, generation fencing, and rollback resets.
- `halite_drift_guard`: Halite-contamination drift evaluation, max-shifted log-stabilized shard weighting, robust outlier pond quarantine, and baseline-version fencing.
- `pond_ledger_wal`: Thread-safe SQLite WAL persistence (`pond_revisions`, `salinity_ledger`, `withdrawn_ponds`) with `BEGIN IMMEDIATE` optimistic concurrency, idempotent batch-key replay/conflict checks, late withdrawals, and rollbacks.
- `brine_parity_bench`: Six-mode execution parity checker (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`), fault-replay harness, and `tracemalloc` O(N) memory/latency benchmark.

## HTTP API & Configuration

Default runtime parameters live in `config/defaults.json`. The standard-library `ThreadingHTTPServer` exposes:

- `GET /healthz`: Service liveness, active generation fence, and baseline version.
- `GET /routes`: Machine-readable list of supported endpoints.
- `GET /api/v1/brine/status`: Active weights, bias, step counter, quarantined ponds, and WAL journal telemetry.
- `POST /api/v1/brine/batches`: Submit a solar pond micro-batch with optimistic `expected_generation` and idempotent `batch_key`.
- `POST /api/v1/brine/rollback`: Roll back ledger state to a prior `target_revision_id` and fence downstream normalization, reduction, gradient, and drift modules.
- `POST /api/v1/brine/parity`: Execute the six-mode numerical parity audit over synthetic or supplied pond telemetry.

## Phase-2 Roadmap

See `docs/DESIGN.md` and `docs/SPEC.md` for architecture details and planned Phase-2 extensions:

1. Multi-node RPC transport for cross-site evaporation field shard aggregation.
2. Nonlinear brine solubility phase-diagram feature expansions for high-temperature summer seasons.
3. Streaming WAL checkpoint compaction and archival export to object storage.

## Container Deployment (Optional)

To build and run the HTTP service in a container mapped to host port `18573`:

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18573/healthz
```
