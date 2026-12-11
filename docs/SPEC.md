# Technical Specification: Bittern Carnallite Grad

## Data Contracts

### Brine Telemetry Record (`BrineSample`)

| Field | Type | Description |
| --- | --- | --- |
| `sample_id` | `str` | Unique observation identifier used for canonical sorting |
| `pond_id` | `str` | Crystallizer pond identifier used for routing, quarantine, and withdrawal |
| `solar_day_ts` | `int` | Unix timestamp subject to causal `cutoff_solar_ts` |
| `baume_density` | `float` | Brine density in degrees Baume |
| `mg_k_ratio` | `float` | Magnesium-to-potassium molar concentration ratio |
| `brine_depth_cm` | `float` | Crystallizer brine depth in centimeters |
| `wind_evap_index` | `float` | Wind-driven evaporation index |
| `carnallite_yield_rate` | `float` | Target carnallite precipitation rate |
| `is_dry_pan` | `bool` | Mask flag excluding dry-pan or padded records |
| `weight` | `float` | Positive sample importance weight |

### SQLite WAL Tables (`pond_ledger_wal`)

- `pond_revisions`: Stores immutable checkpoint snapshots (`weights_json`, `anchor_json`, `drift_json`), `baseline_version`, unique `generation`, unique `batch_key`, `payload_hash`, and lifecycle `status` (`ACTIVE` or `ROLLED_BACK`).
- `salinity_ledger`: Stores per-sample active contribution entries linked to `revision_id` with `active_flag` deactivated upon pond withdrawal or rollback.
- `withdrawn_ponds`: Audit trail recording late pond retractions (`pond_id`, `batch_key`, `reason`, `retracted_at`, `target_generation`).
- `ledger_fence`: Singleton row holding strictly monotonic `active_generation` and `active_revision_id`.

## Operational Guarantees

1. **Six-Mode Parity**: `single`, `micro`, `full`, `shuffled`, `sharded`, and `padded` executions over the same valid dataset under a fixed normalization snapshot produce zero weight delta (`max_weight_delta == 0.0`) and identical `reduction_digest`.
2. **Causal Isolation**: Any record with `solar_day_ts > cutoff_solar_ts` is rejected prior to normalization fitting and gradient accumulation.
3. **Shift & Zero-Variance Safety**: Adding a constant baseline offset (e.g. `1e9`) leaves normalized variances and scaled features invariant within `1e-18`. Constant features yield exact `0` scaled values without `NaN`.
4. **Late Pond Retraction**: Calling `retract_pond` removes the pond's contributions and recomputes an exact reduction digest identical to excluding that pond prior to ingestion.
5. **Bounded Streaming Memory**: Streaming benchmark execution with `retain_contributions=False` maintains linear `O(N)` memory overhead verified via `tracemalloc`.

## CLI & HTTP Interface Specification

### CLI Commands

- `python3 -m bittern_carnallite_grad demo [--db PATH]`
- `python3 -m bittern_carnallite_grad bench [--items N] [--batches B] [--seed S]`
- `python3 -m bittern_carnallite_grad fault-replay [--samples N] [--seed S]`
- `python3 -m bittern_carnallite_grad serve [--host HOST] [--port PORT] [--db PATH]`

### HTTP Status Codes

- `200 OK`: Successful health check, route listing, status query, batch commit (including idempotent replay), rollback, or parity run.
- `400 Bad Request`: Malformed JSON, missing required fields, unknown revision ID, or invalid numeric arguments.
- `404 Not Found`: Unrecognized HTTP method/path combination.
- `409 Conflict`: Optimistic `ConcurrencyConflictError`, `IdempotencyConflictError`, or `GenerationFenceError`.

## Phase-2 Scope Boundaries

Out of scope for v0.1 and reserved for Phase-2:

- Multi-writer external RDBMS replication beyond single-host SQLite WAL.
- Automated brine sluice-gate hardware control loops driven by drift alerts.
- Online hyperparameter search for seasonal decay and proximal regularization schedules.
