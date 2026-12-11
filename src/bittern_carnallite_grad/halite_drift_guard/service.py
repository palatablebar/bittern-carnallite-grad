"""Cross-batch halite drift monitor with stabilized shard weights and quarantine."""

from __future__ import annotations

import math
from statistics import median
from typing import Sequence

from ..evap_shard_sum.contracts import ShardReduction
from ..salinity_shift_norm.contracts import ScaledObservation
from .contracts import (
    DriftConfig,
    DriftReport,
    DriftStateSnapshot,
    PondHealthScore,
)


def stabilized_shard_weights(
    raw_logits: Sequence[float],
    temperature: float = 1.0,
) -> tuple[float, ...]:
    """Convert arbitrary-scale shard scores into bounded weights without overflow."""
    if not raw_logits:
        return ()
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError("temperature must be a finite positive float")

    scaled: list[float] = []
    for val in raw_logits:
        if not math.isfinite(val):
            raise ValueError("raw_logits must contain finite floats only")
        scaled.append(val / temperature)

    peak = max(scaled)
    exps: list[float] = []
    for item in scaled:
        diff = item - peak
        if diff < -700.0:
            exps.append(0.0)
        else:
            exps.append(math.exp(diff))

    denom = math.fsum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(raw_logits)
        return tuple(uniform for _ in raw_logits)
    return tuple(val / denom for val in exps)


class HaliteDriftGuardService:
    """Monitors halite contamination drift, quarantines outlier ponds, and fences versions."""

    def __init__(self, config: DriftConfig | None = None) -> None:
        self._cfg = config or DriftConfig()
        if self._cfg.drift_threshold <= 0.0:
            raise ValueError("drift_threshold must be positive")
        if self._cfg.quarantine_z_threshold <= 0.0:
            raise ValueError("quarantine_z_threshold must be positive")
        self._baseline_version: int = 0
        self._quarantined: set[str] = set()
        self._last_drift_score: float = 0.0
        self._evaluated_batches: int = 0

    @property
    def baseline_version(self) -> int:
        return self._baseline_version

    @property
    def quarantined_ponds(self) -> tuple[str, ...]:
        return tuple(sorted(self._quarantined))

    def snapshot_state(self) -> DriftStateSnapshot:
        """Capture serializable drift state for ledger persistence."""
        return DriftStateSnapshot(
            baseline_version=self._baseline_version,
            quarantined_ponds=tuple(sorted(self._quarantined)),
            last_drift_score=self._last_drift_score,
            evaluated_batches=self._evaluated_batches,
        )

    def set_baseline_version(self, baseline_version: int) -> None:
        """Advance baseline version and clear prior contamination quarantines."""
        if baseline_version != self._baseline_version:
            self._baseline_version = baseline_version
            self._quarantined.clear()
            self._last_drift_score = 0.0
            self._evaluated_batches = 0

    def evaluate_batch(
        self,
        observations: Sequence[ScaledObservation],
        shard_reductions: Sequence[ShardReduction] = (),
        baseline_version: int | None = None,
    ) -> DriftReport:
        """Compute halite contamination drift, quarantine outliers, and weight shards."""
        target_ver = (
            baseline_version if baseline_version is not None else self._baseline_version
        )
        if target_ver != self._baseline_version:
            raise ValueError(
                f"Drift guard fenced at baseline_version={self._baseline_version}, got {target_ver}"
            )

        if not observations:
            shard_w = self._compute_shard_weights(shard_reductions)
            return DriftReport(
                baseline_version=self._baseline_version,
                drift_score=0.0,
                drift_alert=False,
                quarantined_ponds=tuple(sorted(self._quarantined)),
                shard_weights=shard_w,
                pond_scores=(),
            )

        by_pond: dict[str, list[ScaledObservation]] = {}
        for obs in observations:
            by_pond.setdefault(obs.pond_id, []).append(obs)

        pond_ids = sorted(by_pond.keys())
        pond_magnitudes: dict[str, float] = {}
        for pid in pond_ids:
            rows = by_pond[pid]
            dim = len(rows[0].scaled_features)
            mean_sq = 0.0
            for col in range(dim):
                col_mean = math.fsum(float(r.scaled_features[col]) for r in rows) / len(rows)
                mean_sq += col_mean * col_mean
            pond_magnitudes[pid] = math.sqrt(mean_sq)

        mag_values = [pond_magnitudes[pid] for pid in pond_ids]
        center_mag = median(mag_values)
        abs_devs = [abs(val - center_mag) for val in mag_values]
        mad = median(abs_devs) if abs_devs else 0.0
        robust_scale = max(1.4826 * mad, self._cfg.mad_floor)

        raw_logits: list[float] = []
        deviations: dict[str, float] = {}
        newly_quarantined: set[str] = set()
        for pid in pond_ids:
            dev = abs(pond_magnitudes[pid] - center_mag) / robust_scale
            deviations[pid] = dev
            if dev > self._cfg.quarantine_z_threshold or pond_magnitudes[pid] > (
                self._cfg.quarantine_z_threshold * 1.5
            ):
                newly_quarantined.add(pid)
                raw_logits.append(-250.0)
            else:
                raw_logits.append(-dev)

        self._quarantined.update(newly_quarantined)
        pond_weights = stabilized_shard_weights(raw_logits, self._cfg.logit_temperature)

        pond_scores = tuple(
            PondHealthScore(
                pond_id=pid,
                sample_count=len(by_pond[pid]),
                deviation_score=deviations[pid],
                raw_logit=raw_logits[idx],
                normalized_weight=pond_weights[idx],
                quarantined=(pid in self._quarantined),
            )
            for idx, pid in enumerate(pond_ids)
        )

        healthy_obs = [obs for obs in observations if obs.pond_id not in self._quarantined]
        active_obs = healthy_obs if healthy_obs else list(observations)
        dim = len(active_obs[0].scaled_features)
        drift_sq = 0.0
        for col in range(dim):
            mean_col = math.fsum(float(r.scaled_features[col]) for r in active_obs) / len(
                active_obs
            )
            drift_sq += mean_col * mean_col
        drift_score = math.sqrt(drift_sq)
        drift_alert = drift_score > self._cfg.drift_threshold or bool(newly_quarantined)

        self._last_drift_score = drift_score
        self._evaluated_batches += 1
        shard_w = self._compute_shard_weights(shard_reductions)

        return DriftReport(
            baseline_version=self._baseline_version,
            drift_score=drift_score,
            drift_alert=drift_alert,
            quarantined_ponds=tuple(sorted(self._quarantined)),
            shard_weights=shard_w,
            pond_scores=pond_scores,
        )

    def _compute_shard_weights(
        self,
        shard_reductions: Sequence[ShardReduction],
    ) -> tuple[float, ...]:
        """Compute overflow-safe shard consensus weights penalizing quarantined ponds."""
        if not shard_reductions:
            return ()
        logits: list[float] = []
        for red in sorted(shard_reductions, key=lambda item: item.shard_id):
            if red.sample_count == 0:
                logits.append(-500.0)
                continue
            bad_samples = sum(cnt for pid, cnt in red.pond_counts if pid in self._quarantined)
            healthy_ratio = (red.sample_count - bad_samples) / red.sample_count
            weight_signal = math.log1p(float(red.weight_sum))
            logits.append(weight_signal * healthy_ratio - (1.0 - healthy_ratio) * 50.0)
        return stabilized_shard_weights(logits, self._cfg.logit_temperature)

    def rollback_to_snapshot(self, snapshot: DriftStateSnapshot) -> DriftStateSnapshot:
        """Restore drift guard state and quarantine set to a ledger checkpoint."""
        self._baseline_version = snapshot.baseline_version
        self._quarantined = set(snapshot.quarantined_ponds)
        self._last_drift_score = snapshot.last_drift_score
        self._evaluated_batches = snapshot.evaluated_batches
        return self.snapshot_state()
