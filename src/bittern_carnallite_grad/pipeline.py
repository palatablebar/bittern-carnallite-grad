"""End-to-end orchestration pipeline propagating baseline versions and rollbacks."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .brine_pond_ingest.contracts import BrineSample, IngestPolicy
from .brine_pond_ingest.service import BrinePondIngestService
from .carnallite_accum.contracts import AccumulatorConfig, ModelWeightsState
from .carnallite_accum.service import CarnalliteAccumService
from .evap_shard_sum.contracts import MergedReduction
from .evap_shard_sum.service import EvapShardSumService
from .halite_drift_guard.contracts import DriftConfig, DriftStateSnapshot
from .halite_drift_guard.service import HaliteDriftGuardService
from .pond_ledger_wal.service import PondLedgerWalService
from .salinity_shift_norm.contracts import NormConfig, NormSnapshot
from .salinity_shift_norm.service import SalinityShiftNormService


@dataclass(frozen=True)
class PipelineConfig:
    """Unified configuration for the solar bittern gradient alignment pipeline."""

    shard_count: int = 4
    trim_fraction: float = 0.1
    variance_floor: float = 1e-12
    decimal_precision: int = 30
    base_learning_rate: float = 0.08
    seasonal_decay: float = 0.05
    proximal_l2: float = 0.02
    max_grad_norm: float = 2.5
    drift_threshold: float = 0.45
    quarantine_z_threshold: float = 3.25
    logit_temperature: float = 1.0
    db_path: str = ":memory:"

    @classmethod
    def from_json_file(cls, path: str | Path, db_path: str | None = None) -> "PipelineConfig":
        """Load pipeline parameters from a JSON configuration file."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            shard_count=int(raw.get("shard_count", 4)),
            trim_fraction=float(raw.get("trim_fraction", 0.1)),
            variance_floor=float(raw.get("variance_floor", 1e-12)),
            decimal_precision=int(raw.get("decimal_precision", 30)),
            base_learning_rate=float(raw.get("base_learning_rate", 0.08)),
            seasonal_decay=float(raw.get("seasonal_decay", 0.05)),
            proximal_l2=float(raw.get("proximal_l2", 0.02)),
            max_grad_norm=float(raw.get("max_grad_norm", 2.5)),
            drift_threshold=float(raw.get("drift_threshold", 0.45)),
            quarantine_z_threshold=float(raw.get("quarantine_z_threshold", 3.25)),
            logit_temperature=float(raw.get("logit_temperature", 1.0)),
            db_path=db_path if db_path is not None else str(raw.get("default_db_path", ":memory:")),
        )


class BitternGradPipeline:
    """Coordinates ingestion, scaling, shard reduction, gradient updates, drift, and WAL ledger."""

    def __init__(self, config: PipelineConfig | None = None) -> None:
        self._cfg = config or PipelineConfig()
        self._lock = threading.RLock()
        self.ingest = BrinePondIngestService(default_shard_count=self._cfg.shard_count)
        self.norm = SalinityShiftNormService(
            NormConfig(
                trim_fraction=self._cfg.trim_fraction,
                variance_floor=self._cfg.variance_floor,
                decimal_precision=self._cfg.decimal_precision,
            )
        )
        self.reducer = EvapShardSumService(decimal_precision=self._cfg.decimal_precision)
        self.accum = CarnalliteAccumService(
            AccumulatorConfig(
                base_learning_rate=self._cfg.base_learning_rate,
                seasonal_decay=self._cfg.seasonal_decay,
                proximal_l2=self._cfg.proximal_l2,
                max_grad_norm=self._cfg.max_grad_norm,
                decimal_precision=self._cfg.decimal_precision,
            )
        )
        self.drift = HaliteDriftGuardService(
            DriftConfig(
                drift_threshold=self._cfg.drift_threshold,
                quarantine_z_threshold=self._cfg.quarantine_z_threshold,
                logit_temperature=self._cfg.logit_temperature,
            )
        )
        self.ledger = PondLedgerWalService(db_path=self._cfg.db_path)
        self._batch_reductions: dict[str, MergedReduction] = {}
        self._restore_from_ledger_if_present()

    def _restore_from_ledger_if_present(self) -> None:
        active_rev = self.ledger.get_active_revision()
        if active_rev is None:
            return
        active_gen, _ = self.ledger.current_fence()
        snap = NormSnapshot.from_dict(active_rev.anchor_snapshot)
        self.norm.rollback_to_version(active_rev.baseline_version, snapshot=snap)
        self.reducer.reset_for_version(active_rev.baseline_version)
        weights = ModelWeightsState.from_dict(active_rev.weights_state)
        self.accum.reset_to_state(
            ModelWeightsState(
                weights=weights.weights,
                bias=weights.bias,
                step=weights.step,
                generation=active_gen,
                baseline_version=active_rev.baseline_version,
            )
        )
        self.drift.rollback_to_snapshot(DriftStateSnapshot.from_dict(active_rev.drift_state))

    def close(self) -> None:
        with self._lock:
            self.ledger.close()

    def submit_batch(
        self,
        *,
        batch_key: str,
        samples: Sequence[BrineSample],
        expected_generation: int | None = None,
        cutoff_solar_ts: int | None = None,
        recalibrate_baseline: bool = False,
    ) -> dict[str, Any]:
        """Process a micro-batch end-to-end with deterministic alignment and WAL durability."""
        with self._lock:
            cur_gen, _ = self.ledger.current_fence()
            exp_gen = cur_gen if expected_generation is None else expected_generation

            policy = IngestPolicy(
                cutoff_solar_ts=cutoff_solar_ts,
                shard_count=self._cfg.shard_count,
            )
            filtered = self.ingest.filter_and_sort(samples, policy)
            payload_hash = filtered.payload_digest

            # Snapshot pre-step state so idempotent replays or conflicts leave memory clean.
            prev_norm_ver = self.norm.active_version
            prev_norm_snap = self.norm.active_snapshot
            prev_weights = self.accum.state
            prev_drift = self.drift.snapshot_state()

            try:
                if prev_norm_snap is None or prev_norm_snap.is_empty or recalibrate_baseline:
                    target_ver = prev_norm_ver + 1
                    snap = self.norm.fit_snapshot(filtered.valid_samples, baseline_version=target_ver)
                    self.accum.set_baseline_version(target_ver, generation=cur_gen)
                    self.drift.set_baseline_version(target_ver)
                else:
                    snap = prev_norm_snap
                    target_ver = snap.baseline_version

                shards = self.ingest.partition_shards(filtered, shard_count=self._cfg.shard_count)
                shard_reds = []
                scaled_all = []
                for part in shards:
                    scaled = self.norm.transform(part.samples, snapshot=snap)
                    scaled_all.extend(scaled)
                    shard_reds.append(
                        self.reducer.reduce_shard(part.shard_id, scaled, baseline_version=target_ver)
                    )
                merged = self.reducer.merge_reductions(shard_reds, baseline_version=target_ver)
                drift_report = self.drift.evaluate_batch(scaled_all, shard_reds, baseline_version=target_ver)

                self.accum.stage_reduction(
                    merged,
                    expected_generation=cur_gen,
                    expected_baseline_version=target_ver,
                )
                step_res = self.accum.commit_step(
                    expected_generation=cur_gen,
                    expected_baseline_version=target_ver,
                    next_generation=cur_gen + 1,
                )
                receipt = self.ledger.commit_revision(
                    batch_key=batch_key,
                    payload_hash=payload_hash,
                    expected_generation=exp_gen,
                    baseline_version=target_ver,
                    weights_state=step_res.state.to_dict(),
                    anchor_snapshot=snap.to_dict(),
                    drift_state=self.drift.snapshot_state().to_dict(),
                    ledger_entries=[c.to_dict() for c in merged.contributions],
                )
                if receipt.idempotent_replay:
                    self._restore_previous(prev_norm_ver, prev_norm_snap, prev_weights, prev_drift)
                else:
                    self._batch_reductions[batch_key] = merged
            except Exception:
                self._restore_previous(prev_norm_ver, prev_norm_snap, prev_weights, prev_drift)
                raise

            rev = receipt.revision
            return {
                "revision_id": rev.revision_id,
                "generation": receipt.active_generation,
                "baseline_version": rev.baseline_version,
                "batch_key": rev.batch_key,
                "idempotent_replay": receipt.idempotent_replay,
                "valid_samples": len(filtered.valid_samples),
                "rejected_counts": self.ingest.summarize_rejections(filtered),
                "reduction_digest": merged.reduction_digest,
                "weights": rev.weights_state["weights"],
                "bias": rev.weights_state["bias"],
                "drift_report": drift_report.to_dict(),
            }

    def _restore_previous(
        self,
        prev_ver: int,
        prev_snap: NormSnapshot | None,
        prev_weights: ModelWeightsState,
        prev_drift: DriftStateSnapshot,
    ) -> None:
        self.norm.rollback_to_version(prev_ver, snapshot=prev_snap)
        self.accum.reset_to_state(prev_weights)
        self.drift.rollback_to_snapshot(prev_drift)

    def withdraw_pond(
        self,
        *,
        pond_id: str,
        batch_key: str,
        reason: str,
        expected_generation: int | None = None,
    ) -> dict[str, Any]:
        """Retract a pond from WAL ledger and synchronize generation fencing."""
        with self._lock:
            cur_gen, _ = self.ledger.current_fence()
            exp_gen = cur_gen if expected_generation is None else expected_generation
            receipt = self.ledger.withdraw_pond(
                pond_id=pond_id,
                batch_key=batch_key,
                reason=reason,
                expected_generation=exp_gen,
            )
            retracted_digest: str | None = None
            if batch_key in self._batch_reductions:
                updated = self.reducer.retract_pond(self._batch_reductions[batch_key], pond_id)
                self._batch_reductions[batch_key] = updated
                retracted_digest = updated.reduction_digest

            st = self.accum.state
            self.accum.reset_to_state(
                ModelWeightsState(
                    weights=st.weights,
                    bias=st.bias,
                    step=st.step,
                    generation=receipt.new_generation,
                    baseline_version=st.baseline_version,
                )
            )
            return {
                "withdrawal_id": receipt.withdrawal_id,
                "pond_id": pond_id,
                "batch_key": batch_key,
                "retracted_entries": receipt.retracted_entries,
                "new_generation": receipt.new_generation,
                "retracted_digest": retracted_digest,
            }

    def rollback(
        self,
        target_revision_id: int,
        expected_generation: int | None = None,
    ) -> dict[str, Any]:
        """Atomically roll back WAL ledger and fence scaling, reduction, gradient, and drift state."""
        with self._lock:
            restored_rev, fenced_gen = self.ledger.rollback_to_revision(
                target_revision_id=target_revision_id,
                expected_generation=expected_generation,
            )
            snap = NormSnapshot.from_dict(restored_rev.anchor_snapshot)
            self.norm.rollback_to_version(restored_rev.baseline_version, snapshot=snap)
            self.reducer.reset_for_version(restored_rev.baseline_version)
            weights = ModelWeightsState.from_dict(restored_rev.weights_state)
            self.accum.reset_to_state(
                ModelWeightsState(
                    weights=weights.weights,
                    bias=weights.bias,
                    step=weights.step,
                    generation=fenced_gen,
                    baseline_version=restored_rev.baseline_version,
                )
            )
            self.drift.rollback_to_snapshot(DriftStateSnapshot.from_dict(restored_rev.drift_state))
            self._batch_reductions.clear()
            return {
                "restored_revision_id": restored_rev.revision_id,
                "fenced_generation": fenced_gen,
                "baseline_version": restored_rev.baseline_version,
                "weights": restored_rev.weights_state["weights"],
                "bias": restored_rev.weights_state["bias"],
                "quarantined_ponds": list(self.drift.quarantined_ponds),
            }

    def status(self) -> dict[str, Any]:
        """Expose current pipeline checkpoint, generation fence, and ledger telemetry."""
        with self._lock:
            gen, rev_id = self.ledger.current_fence()
            st = self.accum.state
            return {
                "active_generation": gen,
                "active_revision_id": rev_id,
                "baseline_version": self.norm.active_version,
                "step": st.step,
                "weights": [str(w) for w in st.weights],
                "bias": str(st.bias),
                "quarantined_ponds": list(self.drift.quarantined_ponds),
                "active_ledger_rows": self.ledger.active_ledger_count(),
                "total_revisions": len(self.ledger.list_revisions()),
                "journal_mode": self.ledger.journal_mode(),
            }
