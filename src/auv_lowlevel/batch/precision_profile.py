"""Precision-mode contracts and isolated policy profiling helpers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path

import torch
from torch import Tensor

from auv_lowlevel.base_controller import sha256_file
from auv_lowlevel.batch.checkpoint import validate_pc_checkpoint_metadata
from auv_lowlevel.batch.pc_policy import (
    PC_ACTOR_STATE_DIM,
    PC_CRITIC_STATE_DIM,
    PC_SIDE_CHANNEL_DIM,
    PCActorCritic,
    PCPolicyLayout,
    pc_schema_hash,
)


class PrecisionMode(str, Enum):
    FP32 = "fp32_baseline"
    TF32 = "tf32"
    BF16 = "bf16_autocast"
    FP16 = "fp16_autocast_scaled"


@dataclass(frozen=True)
class PrecisionModeSpec:
    mode: PrecisionMode
    enable_tf32: bool
    autocast_dtype: torch.dtype | None
    use_grad_scaler: bool


@dataclass(frozen=True)
class PrecisionBatch:
    actor_obs: Tensor
    critic_obs: Tensor
    actor_target: Tensor
    critic_target: Tensor


@dataclass(frozen=True)
class LoadedPrecisionPolicy:
    policy: PCActorCritic
    metadata: dict
    actor_obs_dim: int
    critic_obs_dim: int
    action_dim: int
    checkpoint_sha256: str


_SPECS = {
    PrecisionMode.FP32: PrecisionModeSpec(PrecisionMode.FP32, False, None, False),
    PrecisionMode.TF32: PrecisionModeSpec(PrecisionMode.TF32, True, None, False),
    PrecisionMode.BF16: PrecisionModeSpec(
        PrecisionMode.BF16, False, torch.bfloat16, False
    ),
    PrecisionMode.FP16: PrecisionModeSpec(
        PrecisionMode.FP16, False, torch.float16, True
    ),
}


def precision_mode_spec(mode: PrecisionMode | str) -> PrecisionModeSpec:
    try:
        parsed = PrecisionMode(mode)
    except ValueError as error:
        raise ValueError(f"unknown precision mode: {mode!r}") from error
    return _SPECS[parsed]


def make_precision_batch(
    *,
    actor_obs_dim: int,
    critic_obs_dim: int,
    action_dim: int,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> PrecisionBatch:
    if min(actor_obs_dim, critic_obs_dim, action_dim, batch_size) <= 0:
        raise ValueError("batch dimensions must be positive")
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    def random(shape: tuple[int, ...]) -> Tensor:
        return torch.randn(shape, generator=generator, device=device)

    return PrecisionBatch(
        actor_obs=random((batch_size, actor_obs_dim)),
        critic_obs=random((batch_size, critic_obs_dim)),
        actor_target=random((batch_size, action_dim)),
        critic_target=random((batch_size, 1)),
    )


def infer_pc_policy_dims(training_config_path: Path) -> tuple[int, int, int]:
    payload = _load_config_payload(training_config_path)
    pc = payload.get("pc")
    history = payload.get("history")
    if not isinstance(pc, dict) or not isinstance(history, dict):
        raise ValueError("precision profiling requires a PC config with history")
    actor_layout = PCPolicyLayout(
        state_dim=PC_ACTOR_STATE_DIM,
        path_dim=int(pc["path_dim"]),
        current_dim=(
            PC_SIDE_CHANNEL_DIM if bool(pc["actor_current_encoder_enabled"]) else 0
        ),
        short_window=int(history["short_window"]),
        long_window=int(history["long_window"]),
        command_dim=int(pc["actor_command_dim"]),
        history_path_dim=int(pc.get("history_path_dim", pc["path_dim"])),
    )
    critic_layout = PCPolicyLayout(
        state_dim=PC_CRITIC_STATE_DIM,
        path_dim=int(pc["critic_path_dim"]),
        short_window=int(history["short_window"]),
        long_window=int(history["long_window"]),
        command_dim=int(pc["critic_command_dim"]),
    )
    return actor_layout.flat_dim, critic_layout.flat_dim, 3


def _load_config_payload(training_config_path: Path) -> dict:
    payload = json.loads(training_config_path.read_text(encoding="utf-8"))
    if not isinstance(payload.get("pc"), dict) or not isinstance(
        payload.get("history"), dict
    ):
        raise ValueError("precision profiling requires a PC config with history")
    return payload


def build_precision_policy(
    training_config_path: Path, *, device: torch.device
) -> PCActorCritic:
    payload = _load_config_payload(training_config_path)
    actor_dim, critic_dim, action_dim = infer_pc_policy_dims(training_config_path)
    pc = payload["pc"]
    history = payload["history"]
    policy_cfg = payload["policy"]
    encoder = payload["encoder"]
    return PCActorCritic(
        actor_dim,
        critic_dim,
        action_dim,
        history_short_window=int(history["short_window"]),
        history_long_window=int(history["long_window"]),
        d_z_total=int(pc["d_z_total"]),
        n_in_reserved=int(pc["n_in_reserved"]),
        n_z_reserved=int(pc["n_z_reserved"]),
        state_encoder_hidden_dims=tuple(pc["state_encoder_hidden_dims"]),
        dade=encoder,
        dade_enabled=bool(pc["dade_enabled"]),
        aux_current_coef=float(pc["aux_current_coef"]),
        aux_current_steps=int(pc["aux_current_steps"]),
        dade_warmstart_input_scale=float(pc["dade_warmstart_input_scale"]),
        dade_action_head_enabled=bool(pc["dade_action_head_enabled"]),
        dade_action_head_isolated=bool(pc["dade_action_head_isolated"]),
        dade_state_mode=str(pc["dade_state_mode"]),
        dade_history_mode=str(pc["dade_history_mode"]),
        actor_state_mode=str(pc["actor_state_mode"]),
        actor_command_dim=int(pc["actor_command_dim"]),
        critic_command_dim=int(pc["critic_command_dim"]),
        history_path_dim=int(pc.get("history_path_dim", pc["path_dim"])),
        path_dim=int(pc["path_dim"]),
        critic_path_dim=int(pc["critic_path_dim"]),
        critic_path_encoder_hidden_dims=tuple(pc["critic_path_encoder_hidden_dims"]),
        critic_path_encoder_alpha=float(pc["critic_path_encoder_alpha"]),
        critic_path_encoder_zero_init=bool(pc["critic_path_encoder_zero_init"]),
        path_encoder_hidden_dims=tuple(pc["path_encoder_hidden_dims"]),
        path_encoder_alpha=float(pc["path_encoder_alpha"]),
        path_encoder_zero_init=bool(pc["path_encoder_zero_init"]),
        actor_current_encoder_enabled=bool(pc["actor_current_encoder_enabled"]),
        actor_current_encoder_hidden_dims=tuple(pc["actor_current_encoder_hidden_dims"]),
        actor_current_encoder_alpha=float(pc["actor_current_encoder_alpha"]),
        actor_hidden_dims=tuple(policy_cfg["actor_hidden_dims"]),
        critic_hidden_dims=tuple(policy_cfg["critic_hidden_dims"]),
        activation=str(policy_cfg["activation"]),
        init_noise_std=float(policy_cfg["init_noise_std"]),
        noise_std_type=str(policy_cfg["noise_std_type"]),
    ).to(device)


def load_precision_policy(
    *,
    training_config_path: Path,
    checkpoint_path: Path,
    device: torch.device,
) -> LoadedPrecisionPolicy:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    actor_dim, critic_dim, action_dim = infer_pc_policy_dims(training_config_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    metadata = validate_pc_checkpoint_metadata(
        checkpoint,
        expected_actor_observation_dim=actor_dim,
        expected_critic_observation_dim=critic_dim,
        expected_schema_hash=pc_schema_hash(),
    )
    if metadata is None:
        raise ValueError("checkpoint has no PC metadata")
    if metadata["training_config_sha256"] != sha256_file(training_config_path):
        raise ValueError("checkpoint training-config hash does not match config")
    policy = build_precision_policy(training_config_path, device=device)
    policy.load_state_dict(checkpoint["model_state_dict"], strict=True)
    policy.eval()
    return LoadedPrecisionPolicy(
        policy=policy,
        metadata=metadata,
        actor_obs_dim=actor_dim,
        critic_obs_dim=critic_dim,
        action_dim=action_dim,
        checkpoint_sha256=sha256_file(checkpoint_path),
    )


__all__ = [
    "PrecisionBatch",
    "LoadedPrecisionPolicy",
    "PrecisionMode",
    "PrecisionModeSpec",
    "build_precision_policy",
    "infer_pc_policy_dims",
    "load_precision_policy",
    "make_precision_batch",
    "precision_mode_spec",
]
