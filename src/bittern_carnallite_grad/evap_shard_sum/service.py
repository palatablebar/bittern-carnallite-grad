"""Canonical sorted-key Decimal(prec=30) compensated shard summation."""

from __future__ import annotations

import hashlib
import json
from decimal import Context, Decimal, localcontext
from typing import Iterable, Sequence

from ..brine_pond_ingest.contracts import FEATURE_NAMES
from ..salinity_shift_norm.contracts import ScaledObservation
from .contracts import MergedReduction, SampleContribution, ShardReduction


def compensated_decimal_sum(values: Sequence[Decimal], ctx: Context) -> Decimal:
    """Accumulate Decimal terms with explicit residual error compensation."""
    running, residual = Decimal("0"), Decimal("0")
    for term in values:
        updated = ctx.add(running, term)
        if abs(running) >= abs(term):
            loss = ctx.add(ctx.subtract(running, updated), term)
        else:
            loss = ctx.add(ctx.subtract(term, updated), running)
        residual = ctx.add(residual, loss)
        running = updated
    return ctx.add(running, residual)


def _qtok(value: Decimal) -> str:
    q = value.quantize(Decimal("0.000000000000000001"))
    return "0.000000000000000000" if q == 0 else format(q, "f")


def _reduction_digest(
    ver: int,
    n: int,
    w: Decimal,
    f: Sequence[Decimal],
    y: Decimal,
    xy: Sequence[Decimal],
    gram: Sequence[Decimal],
) -> str:
    payload = {
        "v": ver,
        "n": n,
        "w": _qtok(w),
        "f": [_qtok(x) for x in f],
        "y": _qtok(y),
        "xy": [_qtok(x) for x in xy],
        "g": [_qtok(x) for x in gram],
    }
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class EvapShardSumService:
    """Reduces, merges, and retracts evaporation pond shard statistics exactly."""

    def __init__(self, decimal_precision: int = 30, feature_dim: int = len(FEATURE_NAMES)) -> None:
        if decimal_precision < 18:
            raise ValueError("decimal_precision must be >= 18")
        if feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        self._precision = decimal_precision
        self._feature_dim = feature_dim
        self._retracted_ponds: set[str] = set()
        self._active_version: int = 0

    @property
    def active_version(self) -> int:
        return self._active_version

    def _build_contribution(self, obs: ScaledObservation, ctx: Context) -> SampleContribution:
        w = obs.weight
        wf = tuple(ctx.multiply(w, x) for x in obs.scaled_features)
        wy = ctx.multiply(w, obs.target_yield)
        wxy = tuple(ctx.multiply(wf_i, obs.target_yield) for wf_i in wf)
        gram = tuple(
            ctx.multiply(wf[i], obs.scaled_features[j])
            for i in range(self._feature_dim)
            for j in range(self._feature_dim)
        )
        return SampleContribution(
            sample_id=obs.sample_id,
            pond_id=obs.pond_id,
            solar_day_ts=obs.solar_day_ts,
            weight=w,
            weighted_features=wf,
            weighted_target=wy,
            weighted_xy=wxy,
            weighted_gram_flat=gram,
            baseline_version=obs.baseline_version,
        )

    def _fold_contributions(
        self,
        contributions: Sequence[SampleContribution],
        ver: int,
    ) -> tuple[Decimal, tuple[Decimal, ...], Decimal, tuple[Decimal, ...], tuple[Decimal, ...], tuple[tuple[str, int], ...], str]:
        ordered = sorted(contributions, key=lambda c: c.canonical_key())
        dim = self._feature_dim
        with localcontext(Context(prec=self._precision)) as ctx:
            w_sum = compensated_decimal_sum([c.weight for c in ordered], ctx)
            f_sums = tuple(compensated_decimal_sum([c.weighted_features[i] for c in ordered], ctx) for i in range(dim))
            y_sum = compensated_decimal_sum([c.weighted_target for c in ordered], ctx)
            xy_sums = tuple(compensated_decimal_sum([c.weighted_xy[i] for c in ordered], ctx) for i in range(dim))
            gram = tuple(compensated_decimal_sum([c.weighted_gram_flat[i] for c in ordered], ctx) for i in range(dim * dim))
        pond_map: dict[str, int] = {}
        for item in ordered:
            pond_map[item.pond_id] = pond_map.get(item.pond_id, 0) + 1
        digest = _reduction_digest(ver, len(ordered), w_sum, f_sums, y_sum, xy_sums, gram)
        return w_sum, f_sums, y_sum, xy_sums, gram, tuple(sorted(pond_map.items())), digest

    def reduce_shard(
        self,
        shard_id: int,
        observations: Sequence[ScaledObservation],
        baseline_version: int = 0,
        retain_contributions: bool = True,
    ) -> ShardReduction:
        """Reduce one shard of scaled observations into deterministic sums."""
        ordered = sorted(observations, key=lambda o: o.canonical_key())
        ver = ordered[0].baseline_version if ordered else baseline_version
        with localcontext(Context(prec=self._precision)) as ctx:
            contribs = tuple(self._build_contribution(obs, ctx) for obs in ordered)
        w_sum, f_sums, y_sum, xy_sums, gram, p_counts, digest = self._fold_contributions(contribs, ver)
        return ShardReduction(
            shard_id=shard_id,
            baseline_version=ver,
            feature_dim=self._feature_dim,
            sample_count=len(ordered),
            weight_sum=w_sum,
            feature_sums=f_sums,
            target_sum=y_sum,
            xy_sums=xy_sums,
            gram_flat=gram,
            pond_counts=p_counts,
            contributions=contribs if retain_contributions else (),
            reduction_digest=digest,
        )

    def merge_reductions(
        self,
        reductions: Iterable[ShardReduction],
        baseline_version: int | None = None,
    ) -> MergedReduction:
        """Merge arbitrary shard or micro-batch reductions with exact invariance."""
        reds = list(reductions)
        ver = baseline_version if baseline_version is not None else (
            max(r.baseline_version for r in reds) if reds else self._active_version
        )
        if not reds:
            return self._empty_merged(ver)

        if any(r.contributions for r in reds):
            by_key = {c.canonical_key(): c for r in reds for c in r.contributions}
            ordered = tuple(by_key[k] for k in sorted(by_key))
            w_sum, f_sums, y_sum, xy_sums, gram, p_counts, digest = self._fold_contributions(ordered, ver)
            return MergedReduction(
                baseline_version=ver,
                feature_dim=self._feature_dim,
                sample_count=len(ordered),
                weight_sum=w_sum,
                feature_sums=f_sums,
                target_sum=y_sum,
                xy_sums=xy_sums,
                gram_flat=gram,
                pond_counts=p_counts,
                contributions=ordered,
                retracted_ponds=tuple(sorted(self._retracted_ponds)),
                reduction_digest=digest,
            )

        ordered_reds = sorted(reds, key=lambda r: (r.shard_id, r.reduction_digest))
        dim = self._feature_dim
        with localcontext(Context(prec=self._precision)) as ctx:
            w_sum = compensated_decimal_sum([r.weight_sum for r in ordered_reds], ctx)
            f_sums = tuple(compensated_decimal_sum([r.feature_sums[i] for r in ordered_reds], ctx) for i in range(dim))
            y_sum = compensated_decimal_sum([r.target_sum for r in ordered_reds], ctx)
            xy_sums = tuple(compensated_decimal_sum([r.xy_sums[i] for r in ordered_reds], ctx) for i in range(dim))
            gram = tuple(compensated_decimal_sum([r.gram_flat[i] for r in ordered_reds], ctx) for i in range(dim * dim))
        pond_map: dict[str, int] = {}
        n_total = sum(r.sample_count for r in ordered_reds)
        for r in ordered_reds:
            for pid, cnt in r.pond_counts:
                pond_map[pid] = pond_map.get(pid, 0) + cnt
        digest = _reduction_digest(ver, n_total, w_sum, f_sums, y_sum, xy_sums, gram)
        return MergedReduction(
            baseline_version=ver,
            feature_dim=dim,
            sample_count=n_total,
            weight_sum=w_sum,
            feature_sums=f_sums,
            target_sum=y_sum,
            xy_sums=xy_sums,
            gram_flat=gram,
            pond_counts=tuple(sorted(pond_map.items())),
            contributions=(),
            retracted_ponds=tuple(sorted(self._retracted_ponds)),
            reduction_digest=digest,
        )

    def retract_pond(self, merged: MergedReduction, pond_id: str) -> MergedReduction:
        """Retract a late-invalidated pond and recompute exact canonical sums."""
        remaining = tuple(c for c in merged.contributions if c.pond_id != pond_id)
        retracted = tuple(sorted(set(merged.retracted_ponds) | {pond_id}))
        w_sum, f_sums, y_sum, xy_sums, gram, p_counts, digest = self._fold_contributions(
            remaining, merged.baseline_version
        )
        return MergedReduction(
            baseline_version=merged.baseline_version,
            feature_dim=merged.feature_dim,
            sample_count=len(remaining),
            weight_sum=w_sum,
            feature_sums=f_sums,
            target_sum=y_sum,
            xy_sums=xy_sums,
            gram_flat=gram,
            pond_counts=p_counts,
            contributions=remaining,
            retracted_ponds=retracted,
            reduction_digest=digest,
        )

    def reset_for_version(self, baseline_version: int) -> None:
        """Reset cached retraction metadata when fencing to a baseline version."""
        self._retracted_ponds.clear()
        self._active_version = baseline_version

    def _empty_merged(self, ver: int) -> MergedReduction:
        dim = self._feature_dim
        zeros = tuple(Decimal("0") for _ in range(dim))
        g_zeros = tuple(Decimal("0") for _ in range(dim * dim))
        digest = _reduction_digest(ver, 0, Decimal("0"), zeros, Decimal("0"), zeros, g_zeros)
        return MergedReduction(
            baseline_version=ver,
            feature_dim=dim,
            sample_count=0,
            weight_sum=Decimal("0"),
            feature_sums=zeros,
            target_sum=Decimal("0"),
            xy_sums=zeros,
            gram_flat=g_zeros,
            pond_counts=(),
            contributions=(),
            retracted_ponds=tuple(sorted(self._retracted_ponds)),
            reduction_digest=digest,
        )
