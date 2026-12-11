"""Trimmed-anchor shift-invariant salinity normalization engine."""

from __future__ import annotations

from decimal import Context, Decimal, localcontext
from typing import Sequence

from ..brine_pond_ingest.contracts import FEATURE_NAMES, BrineSample
from .contracts import NormConfig, NormSnapshot, ScaledObservation


def _decimal_from_float(value: float) -> Decimal:
    """Convert a Python float cleanly into Decimal preserving decimal intent."""
    return Decimal(str(value))


def compute_trimmed_anchor(
    values: Sequence[Decimal],
    trim_fraction: float,
    ctx: Context,
) -> Decimal:
    """Compute a stable trimmed center anchor over sorted decimal values."""
    if not values:
        return Decimal("0")
    ordered = sorted(values)
    count = len(ordered)
    if count <= 2 or trim_fraction <= 0.0:
        mid = count // 2
        if count % 2 == 1:
            return ordered[mid]
        return ctx.divide(ctx.add(ordered[mid - 1], ordered[mid]), Decimal("2"))

    cut = int(count * trim_fraction)
    if cut * 2 >= count:
        cut = max(0, (count - 1) // 2)
    trimmed = ordered[cut : count - cut]
    total = Decimal("0")
    for item in trimmed:
        total = ctx.add(total, item)
    return ctx.divide(total, Decimal(len(trimmed)))


class SalinityShiftNormService:
    """Fits and applies shift-invariant salinity scalers with version fencing."""

    def __init__(self, config: NormConfig | None = None) -> None:
        self._config = config or NormConfig()
        if not 0.0 <= self._config.trim_fraction < 0.5:
            raise ValueError("trim_fraction must be in [0.0, 0.5)")
        if self._config.decimal_precision < 18:
            raise ValueError("decimal_precision must be >= 18")
        self._active_version: int = 0
        self._snapshots: dict[int, NormSnapshot] = {}

    @property
    def active_version(self) -> int:
        return self._active_version

    @property
    def active_snapshot(self) -> NormSnapshot | None:
        return self._snapshots.get(self._active_version)

    def build_empty_snapshot(self, baseline_version: int) -> NormSnapshot:
        """Create a safe neutral snapshot when a pond window has zero samples."""
        dim = len(FEATURE_NAMES)
        zeros = tuple(Decimal("0") for _ in range(dim))
        ones = tuple(Decimal("1") for _ in range(dim))
        flags = tuple(True for _ in range(dim))
        return NormSnapshot(
            baseline_version=baseline_version,
            feature_names=FEATURE_NAMES,
            anchors=zeros,
            means=zeros,
            variances=zeros,
            scales=ones,
            zero_variance_flags=flags,
            sample_count=0,
            total_weight=Decimal("0"),
            is_empty=True,
        )

    def fit_snapshot(
        self,
        samples: Sequence[BrineSample],
        baseline_version: int | None = None,
    ) -> NormSnapshot:
        """Fit a shift-invariant normalization snapshot in high-precision Decimal."""
        target_version = (
            baseline_version if baseline_version is not None else self._active_version + 1
        )
        if not samples:
            snapshot = self.build_empty_snapshot(target_version)
            self._snapshots[target_version] = snapshot
            self._active_version = target_version
            return snapshot

        ordered = sorted(samples, key=lambda item: item.canonical_key())
        dim = len(FEATURE_NAMES)
        floor = _decimal_from_float(self._config.variance_floor)

        with localcontext(Context(prec=self._config.decimal_precision)) as ctx:
            weights = [_decimal_from_float(s.weight) for s in ordered]
            total_weight = Decimal("0")
            for w in weights:
                total_weight = ctx.add(total_weight, w)

            if total_weight <= 0:
                snapshot = self.build_empty_snapshot(target_version)
                self._snapshots[target_version] = snapshot
                self._active_version = target_version
                return snapshot

            anchors: list[Decimal] = []
            means: list[Decimal] = []
            variances: list[Decimal] = []
            scales: list[Decimal] = []
            zero_flags: list[bool] = []

            for col in range(dim):
                col_vals = [_decimal_from_float(s.feature_tuple()[col]) for s in ordered]
                anchor = compute_trimmed_anchor(
                    col_vals,
                    self._config.trim_fraction,
                    ctx,
                )
                shifted = [ctx.subtract(val, anchor) for val in col_vals]

                weighted_shift_sum = Decimal("0")
                for diff, w in zip(shifted, weights):
                    weighted_shift_sum = ctx.add(weighted_shift_sum, ctx.multiply(diff, w))
                mean_shift = ctx.divide(weighted_shift_sum, total_weight)
                exact_mean = ctx.add(anchor, mean_shift)

                weighted_sq_sum = Decimal("0")
                for diff, w in zip(shifted, weights):
                    centered = ctx.subtract(diff, mean_shift)
                    sq = ctx.multiply(centered, centered)
                    weighted_sq_sum = ctx.add(weighted_sq_sum, ctx.multiply(sq, w))
                variance = ctx.divide(weighted_sq_sum, total_weight)

                if variance <= floor:
                    anchors.append(anchor)
                    means.append(exact_mean)
                    variances.append(Decimal("0"))
                    scales.append(Decimal("1"))
                    zero_flags.append(True)
                else:
                    scale = ctx.sqrt(variance)
                    anchors.append(anchor)
                    means.append(exact_mean)
                    variances.append(variance)
                    scales.append(scale)
                    zero_flags.append(False)

            snapshot = NormSnapshot(
                baseline_version=target_version,
                feature_names=FEATURE_NAMES,
                anchors=tuple(anchors),
                means=tuple(means),
                variances=tuple(variances),
                scales=tuple(scales),
                zero_variance_flags=tuple(zero_flags),
                sample_count=len(ordered),
                total_weight=total_weight,
                is_empty=False,
            )

        self._snapshots[target_version] = snapshot
        self._active_version = target_version
        return snapshot

    def transform(
        self,
        samples: Sequence[BrineSample],
        snapshot: NormSnapshot | None = None,
    ) -> tuple[ScaledObservation, ...]:
        """Center and scale observations using shift-first exact arithmetic."""
        active = snapshot or self.active_snapshot
        if active is None:
            raise ValueError("No active normalization snapshot available")
        if not samples or active.is_empty:
            return ()

        ordered = sorted(samples, key=lambda item: item.canonical_key())
        dim = len(active.feature_names)
        results: list[ScaledObservation] = []

        with localcontext(Context(prec=self._config.decimal_precision)) as ctx:
            for sample in ordered:
                raw_feats = sample.feature_tuple()
                scaled_cols: list[Decimal] = []
                for idx in range(dim):
                    if active.zero_variance_flags[idx]:
                        scaled_cols.append(Decimal("0"))
                        continue
                    raw_val = _decimal_from_float(raw_feats[idx])
                    # Subtract anchor first, then mean offset, avoiding large-offset cancellation.
                    shifted_val = ctx.subtract(raw_val, active.anchors[idx])
                    mean_offset = ctx.subtract(active.means[idx], active.anchors[idx])
                    centered = ctx.subtract(shifted_val, mean_offset)
                    scaled_cols.append(ctx.divide(centered, active.scales[idx]))
                results.append(
                    ScaledObservation(
                        sample_id=sample.sample_id,
                        pond_id=sample.pond_id,
                        solar_day_ts=sample.solar_day_ts,
                        scaled_features=tuple(scaled_cols),
                        target_yield=_decimal_from_float(sample.carnallite_yield_rate),
                        weight=_decimal_from_float(sample.weight),
                        baseline_version=active.baseline_version,
                    )
                )
        return tuple(results)

    def rollback_to_version(
        self,
        baseline_version: int,
        snapshot: NormSnapshot | None = None,
    ) -> NormSnapshot:
        """Fence and restore normalization state to a specific baseline version."""
        if snapshot is not None:
            self._snapshots[baseline_version] = snapshot
        if baseline_version not in self._snapshots:
            if baseline_version == 0:
                self._snapshots[0] = self.build_empty_snapshot(0)
            else:
                raise KeyError(f"Unknown baseline_version: {baseline_version}")
        stale_keys = [ver for ver in self._snapshots if ver > baseline_version]
        for ver in stale_keys:
            del self._snapshots[ver]
        self._active_version = baseline_version
        return self._snapshots[baseline_version]
