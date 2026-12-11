import json

import pytest
import torch
from torch import nn

from auv_lowlevel.batch.precision_profile import (
    precision_mode_spec,
    run_precision_benchmark,
)


class DummyPolicy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.actor = nn.Linear(5, 3)
        self.critic = nn.Linear(6, 1)

    def act_inference(self, observation: torch.Tensor) -> torch.Tensor:
        return self.actor(observation)

    def evaluate(self, observation: torch.Tensor) -> torch.Tensor:
        return self.critic(observation)


def _batch(batch_size: int = 8):
    from auv_lowlevel.batch.precision_profile import make_precision_batch

    return make_precision_batch(
        actor_obs_dim=5,
        critic_obs_dim=6,
        action_dim=3,
        batch_size=batch_size,
        device=torch.device("cpu"),
        seed=7,
    )


def test_precision_benchmark_reports_paired_outputs_and_finite_checks() -> None:
    result = run_precision_benchmark(
        policy=DummyPolicy(),
        batch=_batch(),
        spec=precision_mode_spec("fp32_baseline"),
        device=torch.device("cpu"),
        warmup=1,
        repeats=2,
        activation_checkpoint=True,
    )
    assert result["mode"] == "fp32_baseline"
    assert result["median_ms"] >= 0
    assert result["p95_ms"] >= result["median_ms"]
    assert result["finite"] is True
    assert result["numeric_checks"] == {
        "outputs_finite": True,
        "losses_finite": True,
        "gradients_finite": True,
        "parameters_finite": True,
        "fp32_reference_finite": True,
        "grad_scaler_skipped_updates": 0,
    }
    assert "actor_loss" in result
    assert "critic_loss" in result
    assert result["update_direction_cosine_vs_fp32"] == pytest.approx(1.0)
    assert result["actor_output_max_abs_diff_vs_fp32"] == pytest.approx(0.0)
    assert result["critic_value_max_abs_diff_vs_fp32"] == pytest.approx(0.0)
    assert result["precision_state"]["autocast_enabled"] is False
    json.dumps(result)


def test_precision_benchmark_fails_numeric_gate_for_nonfinite_gradients() -> None:
    class NaNGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value: torch.Tensor) -> torch.Tensor:
            return value

        @staticmethod
        def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor]:
            return (torch.full_like(gradient, float("nan")),)

    class NaNGradientPolicy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.5))

        def act_inference(self, observation: torch.Tensor) -> torch.Tensor:
            return NaNGradient.apply(self.weight).expand(observation.shape[0], 3)

        def evaluate(self, observation: torch.Tensor) -> torch.Tensor:
            return NaNGradient.apply(self.weight).expand(observation.shape[0], 1)

    result = run_precision_benchmark(
        policy=NaNGradientPolicy(),
        batch=_batch(),
        spec=precision_mode_spec("fp32_baseline"),
        device=torch.device("cpu"),
        warmup=0,
        repeats=1,
        activation_checkpoint=True,
    )

    assert result["numeric_checks"]["losses_finite"] is True
    assert result["numeric_checks"]["gradients_finite"] is False
    assert result["numeric_checks"]["parameters_finite"] is False
    assert result["finite"] is False
    assert result["update_direction_cosine_vs_fp32"] is None


def test_precision_benchmark_rejects_nonpositive_repeats() -> None:
    with pytest.raises(ValueError):
        run_precision_benchmark(
            policy=DummyPolicy(),
            batch=_batch(),
            spec=precision_mode_spec("fp32_baseline"),
            device=torch.device("cpu"),
            warmup=0,
            repeats=0,
            activation_checkpoint=True,
        )


def test_bounded_cosine_stays_in_valid_range() -> None:
    from auv_lowlevel.batch.precision_profile import _bounded_cosine

    assert _bounded_cosine(1.0001) == 1.0
    assert _bounded_cosine(-1.0001) == -1.0
    assert _bounded_cosine(0.25) == 0.25
    assert _bounded_cosine(float("nan")) is None


def test_update_direction_cosine_compares_reference_and_candidate_updates() -> None:
    from auv_lowlevel.batch.precision_profile import _update_direction_cosine

    assert _update_direction_cosine(
        torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])
    ) == pytest.approx(0.0)
    assert _update_direction_cosine(
        torch.tensor([1.0, 0.0]), torch.tensor([-1.0, 0.0])
    ) == pytest.approx(-1.0)
    assert _update_direction_cosine(torch.zeros(2), torch.tensor([1.0, 0.0])) is None


def test_grad_scaler_reports_an_update_skipped_after_scale_decreases() -> None:
    from auv_lowlevel.batch.precision_profile import _grad_scaler_step_skipped

    assert _grad_scaler_step_skipped(enabled=True, scale_before=65536, scale_after=32768)
    assert not _grad_scaler_step_skipped(enabled=True, scale_before=65536, scale_after=65536)
    assert not _grad_scaler_step_skipped(enabled=False, scale_before=1, scale_after=1)
