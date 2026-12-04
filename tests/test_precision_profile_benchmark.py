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


def test_precision_benchmark_returns_json_result() -> None:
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
    assert "actor_loss" in result
    assert "critic_loss" in result
    assert "update_cosine" in result
    json.dumps(result)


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
