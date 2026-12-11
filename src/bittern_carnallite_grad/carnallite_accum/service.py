"""Proximal L2-regularized micro-batch gradient accumulation service."""

from __future__ import annotations

from decimal import Context, Decimal, localcontext
from typing import Sequence

from ..evap_shard_sum.contracts import MergedReduction, ShardReduction
from ..salinity_shift_norm.contracts import ScaledObservation
from .contracts import (
    AccumulatorConfig,
    GenerationFenceError,
    GradientStepResult,
    ModelWeightsState,
)


def _dec(value: float) -> Decimal:
    return Decimal(str(value))


_PARAM_QUANT = Decimal("1e-20")


def _q20(value: Decimal) -> Decimal:
    quantized = value.quantize(_PARAM_QUANT)
    return Decimal("0") if quantized == 0 else quantized.normalize()


class CarnalliteAccumService:
    """Accumulates exact micro-batch gradients with proximal L2 shrinkage and fencing."""

    def __init__(self, config: AccumulatorConfig | None = None) -> None:
        self._cfg = config or AccumulatorConfig()
        if self._cfg.feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        if self._cfg.base_learning_rate <= 0.0:
            raise ValueError("base_learning_rate must be positive")
        if self._cfg.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")

        zeros = tuple(Decimal("0") for _ in range(self._cfg.feature_dim))
        self._state = ModelWeightsState(
            weights=zeros,
            bias=Decimal("0"),
            step=0,
            generation=0,
            baseline_version=0,
        )
        self._staged_weight_sum = Decimal("0")
        self._staged_feature_sums = list(zeros)
        self._staged_target_sum = Decimal("0")
        self._staged_xy_sums = list(zeros)
        self._staged_gram = [Decimal("0") for _ in range(self._cfg.feature_dim**2)]
        self._staged_samples = 0

    @property
    def state(self) -> ModelWeightsState:
        return self._state

    @property
    def staged_sample_count(self) -> int:
        return self._staged_samples

    def _clear_staged(self) -> None:
        dim = self._cfg.feature_dim
        self._staged_weight_sum = Decimal("0")
        self._staged_feature_sums = [Decimal("0") for _ in range(dim)]
        self._staged_target_sum = Decimal("0")
        self._staged_xy_sums = [Decimal("0") for _ in range(dim)]
        self._staged_gram = [Decimal("0") for _ in range(dim * dim)]
        self._staged_samples = 0

    def _check_fence(self, generation: int, baseline_version: int) -> None:
        if generation != self._state.generation:
            raise GenerationFenceError(
                f"Stale generation {generation}; active generation is {self._state.generation}"
            )
        if baseline_version != self._state.baseline_version:
            raise GenerationFenceError(
                f"Baseline mismatch {baseline_version}; active is {self._state.baseline_version}"
            )

    def set_baseline_version(self, baseline_version: int, generation: int | None = None) -> None:
        """Align active baseline version and clear uncommitted micro-batch buffers."""
        self._clear_staged()
        next_gen = self._state.generation if generation is None else generation
        self._state = ModelWeightsState(
            weights=self._state.weights,
            bias=self._state.bias,
            step=self._state.step,
            generation=next_gen,
            baseline_version=baseline_version,
        )

    def stage_reduction(
        self,
        reduction: MergedReduction | ShardReduction,
        expected_generation: int,
        expected_baseline_version: int,
    ) -> int:
        """Stage a shard or micro-batch reduction into exact high-precision buffers."""
        self._check_fence(expected_generation, expected_baseline_version)
        if reduction.baseline_version != expected_baseline_version:
            raise GenerationFenceError(
                f"Reduction version {reduction.baseline_version} != {expected_baseline_version}"
            )
        if reduction.sample_count == 0 or reduction.weight_sum <= 0:
            return self._staged_samples

        dim = self._cfg.feature_dim
        with localcontext(Context(prec=self._cfg.decimal_precision)) as ctx:
            self._staged_weight_sum = ctx.add(self._staged_weight_sum, reduction.weight_sum)
            self._staged_target_sum = ctx.add(self._staged_target_sum, reduction.target_sum)
            for idx in range(dim):
                self._staged_feature_sums[idx] = ctx.add(
                    self._staged_feature_sums[idx], reduction.feature_sums[idx]
                )
                self._staged_xy_sums[idx] = ctx.add(
                    self._staged_xy_sums[idx], reduction.xy_sums[idx]
                )
            for idx in range(dim * dim):
                self._staged_gram[idx] = ctx.add(
                    self._staged_gram[idx], reduction.gram_flat[idx]
                )
        self._staged_samples += reduction.sample_count
        return self._staged_samples

    def commit_step(
        self,
        expected_generation: int,
        expected_baseline_version: int,
        next_generation: int | None = None,
    ) -> GradientStepResult:
        """Apply clipped proximal L2 gradient update from staged statistics."""
        self._check_fence(expected_generation, expected_baseline_version)
        dim = self._cfg.feature_dim

        with localcontext(Context(prec=self._cfg.decimal_precision)) as ctx:
            lr_denom = ctx.add(
                Decimal("1"),
                ctx.multiply(_dec(self._cfg.seasonal_decay), Decimal(self._state.step)),
            )
            eff_lr = ctx.divide(_dec(self._cfg.base_learning_rate), lr_denom)

            if self._staged_samples == 0 or self._staged_weight_sum <= 0:
                target_gen = (
                    next_generation if next_generation is not None else self._state.generation + 1
                )
                self._state = ModelWeightsState(
                    weights=self._state.weights,
                    bias=self._state.bias,
                    step=self._state.step,
                    generation=target_gen,
                    baseline_version=self._state.baseline_version,
                )
                self._clear_staged()
                zeros = tuple(Decimal("0") for _ in range(dim))
                return GradientStepResult(
                    state=self._state,
                    effective_lr=eff_lr,
                    raw_grad_norm=Decimal("0"),
                    clipped_grad_norm=Decimal("0"),
                    was_clipped=False,
                    sample_count=0,
                    total_weight=Decimal("0"),
                    grad_weights=zeros,
                    grad_bias=Decimal("0"),
                )

            w = self._state.weights
            b = self._state.bias
            total_w = self._staged_weight_sum

            raw_grad_w: list[Decimal] = []
            for row in range(dim):
                dot = Decimal("0")
                offset = row * dim
                for col in range(dim):
                    dot = ctx.add(dot, ctx.multiply(self._staged_gram[offset + col], w[col]))
                pred_term = ctx.add(dot, ctx.multiply(self._staged_feature_sums[row], b))
                numer = ctx.subtract(pred_term, self._staged_xy_sums[row])
                raw_grad_w.append(ctx.divide(numer, total_w))

            bias_dot = Decimal("0")
            for col in range(dim):
                bias_dot = ctx.add(bias_dot, ctx.multiply(self._staged_feature_sums[col], w[col]))
            bias_numer = ctx.subtract(
                ctx.add(bias_dot, ctx.multiply(total_w, b)),
                self._staged_target_sum,
            )
            raw_grad_b = ctx.divide(bias_numer, total_w)

            sq_norm = ctx.multiply(raw_grad_b, raw_grad_b)
            for g in raw_grad_w:
                sq_norm = ctx.add(sq_norm, ctx.multiply(g, g))
            raw_norm = ctx.sqrt(sq_norm)

            max_norm = _dec(self._cfg.max_grad_norm)
            was_clipped = raw_norm > max_norm
            if was_clipped:
                clip_scale = ctx.divide(max_norm, raw_norm)
                grad_w = tuple(ctx.multiply(g, clip_scale) for g in raw_grad_w)
                grad_b = ctx.multiply(raw_grad_b, clip_scale)
                clipped_norm = max_norm
            else:
                grad_w = tuple(raw_grad_w)
                grad_b = raw_grad_b
                clipped_norm = raw_norm

            prox_denom = ctx.add(
                Decimal("1"),
                ctx.multiply(eff_lr, _dec(self._cfg.proximal_l2)),
            )
            new_weights = tuple(
                _q20(ctx.divide(ctx.subtract(w[idx], ctx.multiply(eff_lr, grad_w[idx])), prox_denom))
                for idx in range(dim)
            )
            new_bias = _q20(ctx.subtract(b, ctx.multiply(eff_lr, grad_b)))
            grad_w = tuple(_q20(g) for g in grad_w)
            grad_b = _q20(grad_b)

        sample_count = self._staged_samples
        target_gen = (
            next_generation if next_generation is not None else self._state.generation + 1
        )
        self._state = ModelWeightsState(
            weights=new_weights,
            bias=new_bias,
            step=self._state.step + 1,
            generation=target_gen,
            baseline_version=self._state.baseline_version,
        )
        self._clear_staged()

        return GradientStepResult(
            state=self._state,
            effective_lr=eff_lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            sample_count=sample_count,
            total_weight=total_w,
            grad_weights=grad_w,
            grad_bias=grad_b,
        )

    def predict(self, observations: Sequence[ScaledObservation]) -> tuple[Decimal, ...]:
        """Score scaled observations using active weights."""
        preds: list[Decimal] = []
        with localcontext(Context(prec=self._cfg.decimal_precision)) as ctx:
            for obs in observations:
                acc = self._state.bias
                for w_i, x_i in zip(self._state.weights, obs.scaled_features):
                    acc = ctx.add(acc, ctx.multiply(w_i, x_i))
                preds.append(acc)
        return tuple(preds)

    def reset_to_state(self, snapshot: ModelWeightsState) -> ModelWeightsState:
        """Atomically restore checkpoint state and drop uncommitted gradients."""
        if len(snapshot.weights) != self._cfg.feature_dim:
            raise ValueError("Snapshot weight dimension mismatch")
        self._clear_staged()
        self._state = snapshot
        return self._state
