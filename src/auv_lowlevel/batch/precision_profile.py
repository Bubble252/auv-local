"""Precision-mode contracts and isolated policy profiling helpers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path

import torch
from torch import Tensor

from auv_lowlevel.batch.pc_policy import (
    PC_ACTOR_STATE_DIM,
    PC_CRITIC_STATE_DIM,
    PC_SIDE_CHANNEL_DIM,
    PCPolicyLayout,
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
    payload = json.loads(training_config_path.read_text(encoding="utf-8"))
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


__all__ = [
    "PrecisionBatch",
    "PrecisionMode",
    "PrecisionModeSpec",
    "infer_pc_policy_dims",
    "make_precision_batch",
    "precision_mode_spec",
]
