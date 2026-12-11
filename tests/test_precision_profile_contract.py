import json
from pathlib import Path

import pytest
import torch


def test_precision_matrix_has_frozen_mode_order() -> None:
    payload = json.loads(
        Path("configs/goal196/precision_profile_matrix.json").read_text(encoding="utf-8")
    )
    assert [entry["name"] for entry in payload["modes"]] == [
        "fp32_baseline",
        "tf32",
        "bf16_autocast",
        "fp16_autocast_scaled",
    ]


def test_precision_mode_specs_are_explicit() -> None:
    from auv_lowlevel.batch.precision_profile import precision_mode_spec

    assert precision_mode_spec("tf32").enable_tf32 is True
    assert precision_mode_spec("bf16_autocast").autocast_dtype == torch.bfloat16
    assert precision_mode_spec("bf16_autocast").use_grad_scaler is False
    assert precision_mode_spec("fp16_autocast_scaled").autocast_dtype == torch.float16
    assert precision_mode_spec("fp16_autocast_scaled").use_grad_scaler is True
    with pytest.raises(ValueError):
        precision_mode_spec("fp8")


def test_precision_batch_is_deterministic_and_finite() -> None:
    from auv_lowlevel.batch.precision_profile import make_precision_batch

    first = make_precision_batch(
        actor_obs_dim=1217,
        critic_obs_dim=1126,
        action_dim=3,
        batch_size=16,
        device=torch.device("cpu"),
        seed=86201,
    )
    second = make_precision_batch(
        actor_obs_dim=1217,
        critic_obs_dim=1126,
        action_dim=3,
        batch_size=16,
        device=torch.device("cpu"),
        seed=86201,
    )
    assert first.actor_obs.shape == (16, 1217)
    assert first.critic_obs.shape == (16, 1126)
    assert first.actor_target.shape == (16, 3)
    assert first.critic_target.shape == (16, 1)
    assert torch.equal(first.actor_obs, second.actor_obs)
    assert torch.equal(first.critic_obs, second.critic_obs)
    assert all(
        torch.isfinite(value).all()
        for value in (
            first.actor_obs,
            first.critic_obs,
            first.actor_target,
            first.critic_target,
        )
    )


def test_goal182_fixture_has_exact_policy_dims() -> None:
    from auv_lowlevel.batch.precision_profile import infer_pc_policy_dims

    assert infer_pc_policy_dims(Path("tests/fixtures/goal196/precision_training_config.json")) == (
        1217,
        1126,
        3,
    )


def test_build_precision_policy_matches_goal182_fixture() -> None:
    from auv_lowlevel.batch.precision_profile import build_precision_policy

    policy = build_precision_policy(
        Path("tests/fixtures/goal196/precision_training_config.json"),
        device=torch.device("cpu"),
    )
    assert policy.actor_layout.flat_dim == 1217
    assert policy.critic_layout.flat_dim == 1126
    assert policy.num_actions == 3
    assert policy.actor_dade is not None
    assert policy.critic_dade is not None


def test_load_precision_policy_rejects_missing_checkpoint(tmp_path: Path) -> None:
    from auv_lowlevel.batch.precision_profile import load_precision_policy

    with pytest.raises(FileNotFoundError):
        load_precision_policy(
            training_config_path=Path("tests/fixtures/goal196/precision_training_config.json"),
            checkpoint_path=tmp_path / "missing.pt",
            device=torch.device("cpu"),
        )


def test_precision_context_restores_tf32_state() -> None:
    from auv_lowlevel.batch.precision_profile import precision_context, precision_mode_spec

    original_matmul = torch.backends.cuda.matmul.allow_tf32
    original_cudnn = torch.backends.cudnn.allow_tf32
    original_precision = torch.get_float32_matmul_precision()
    with precision_context(precision_mode_spec("tf32"), torch.device("cpu")):
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
    assert torch.backends.cuda.matmul.allow_tf32 == original_matmul
    assert torch.backends.cudnn.allow_tf32 == original_cudnn
    assert torch.get_float32_matmul_precision() == original_precision


def test_benchmark_reports_tf32_settings_while_mode_is_active() -> None:
    from auv_lowlevel.batch.precision_profile import (
        build_precision_policy,
        make_precision_batch,
        precision_mode_spec,
        run_precision_benchmark,
    )

    policy = build_precision_policy(
        Path("tests/fixtures/goal196/precision_training_config.json"),
        device=torch.device("cpu"),
    )
    batch = make_precision_batch(
        actor_obs_dim=policy.actor_layout.flat_dim,
        critic_obs_dim=policy.critic_layout.flat_dim,
        action_dim=3,
        batch_size=2,
        device=torch.device("cpu"),
        seed=86201,
    )
    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    old_precision = torch.get_float32_matmul_precision()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        result = run_precision_benchmark(
            policy=policy,
            batch=batch,
            spec=precision_mode_spec("tf32"),
            device=torch.device("cpu"),
            warmup=0,
            repeats=1,
            activation_checkpoint=True,
        )
        assert result["precision_state"] == {
            "matmul_allow_tf32": True,
            "cudnn_allow_tf32": True,
            "float32_matmul_precision": "high",
            "autocast_enabled": False,
            "autocast_dtype": None,
            "grad_scaler_enabled": False,
            "grad_scaler_scale_start": None,
            "grad_scaler_scale_end": None,
            "grad_scaler_scale_history": [],
        }
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False
        assert torch.get_float32_matmul_precision() == "highest"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn
        torch.set_float32_matmul_precision(old_precision)


def test_fp32_benchmark_preserves_inherited_precision_settings() -> None:
    from auv_lowlevel.batch.precision_profile import (
        make_precision_batch,
        precision_mode_spec,
        run_precision_benchmark,
    )

    class TinyPolicy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.actor = torch.nn.Linear(5, 3)
            self.critic = torch.nn.Linear(6, 1)

        def act_inference(self, observation: torch.Tensor) -> torch.Tensor:
            return self.actor(observation)

        def evaluate(self, observation: torch.Tensor) -> torch.Tensor:
            return self.critic(observation)

    batch = make_precision_batch(
        actor_obs_dim=5,
        critic_obs_dim=6,
        action_dim=3,
        batch_size=8,
        device=torch.device("cpu"),
        seed=7,
    )

    old_matmul = torch.backends.cuda.matmul.allow_tf32
    old_cudnn = torch.backends.cudnn.allow_tf32
    old_precision = torch.get_float32_matmul_precision()
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        result = run_precision_benchmark(
            policy=TinyPolicy(),
            batch=batch,
            spec=precision_mode_spec("fp32_baseline"),
            device=torch.device("cpu"),
            warmup=0,
            repeats=1,
            activation_checkpoint=True,
        )
        assert result["precision_state"]["matmul_allow_tf32"] is True
        assert result["precision_state"]["cudnn_allow_tf32"] is True
        assert result["precision_state"]["float32_matmul_precision"] == "high"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul
        torch.backends.cudnn.allow_tf32 = old_cudnn
        torch.set_float32_matmul_precision(old_precision)


def test_activation_checkpoint_context_restores_constants() -> None:
    from auv_lowlevel.batch import pc_policy
    from auv_lowlevel.batch.precision_profile import activation_checkpoint_context

    original_history = pc_policy._HISTORY_ENCODER_CHECKPOINT_MIN_TOKENS
    original_policy = pc_policy._POLICY_CHECKPOINT_MIN_BATCH
    with activation_checkpoint_context(False):
        assert pc_policy._HISTORY_ENCODER_CHECKPOINT_MIN_TOKENS > 10**18
        assert pc_policy._POLICY_CHECKPOINT_MIN_BATCH > 10**18
    assert pc_policy._HISTORY_ENCODER_CHECKPOINT_MIN_TOKENS == original_history
    assert pc_policy._POLICY_CHECKPOINT_MIN_BATCH == original_policy
