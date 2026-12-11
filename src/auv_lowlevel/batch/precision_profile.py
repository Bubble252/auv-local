"""Precision-mode contracts and isolated policy profiling helpers."""

from __future__ import annotations

import json
import math
import statistics
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import cast

import torch
from torch import Tensor

from auv_lowlevel.base_controller import sha256_file
from auv_lowlevel.batch import pc_policy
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


@dataclass(frozen=True)
class _UpdateMetrics:
    actor_output: Tensor
    critic_value: Tensor
    actor_loss: float
    critic_loss: float
    outputs_finite: bool
    losses_finite: bool
    gradients_finite: bool
    parameters_finite: bool
    autocast_enabled: bool
    duration_ms: float


_SPECS = {
    PrecisionMode.FP32: PrecisionModeSpec(PrecisionMode.FP32, False, None, False),
    PrecisionMode.TF32: PrecisionModeSpec(PrecisionMode.TF32, True, None, False),
    PrecisionMode.BF16: PrecisionModeSpec(PrecisionMode.BF16, False, torch.bfloat16, False),
    PrecisionMode.FP16: PrecisionModeSpec(PrecisionMode.FP16, False, torch.float16, True),
}


def precision_mode_spec(mode: PrecisionMode | str) -> PrecisionModeSpec:
    try:
        parsed = PrecisionMode(mode)
    except ValueError as error:
        raise ValueError(f"unknown precision mode: {mode!r}") from error
    return _SPECS[parsed]


@contextmanager
def precision_context(spec: PrecisionModeSpec, device: torch.device):
    original_matmul = torch.backends.cuda.matmul.allow_tf32
    original_cudnn = torch.backends.cudnn.allow_tf32
    original_precision = torch.get_float32_matmul_precision()
    try:
        if spec.enable_tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        if spec.autocast_dtype is None or device.type != "cuda":
            yield nullcontext()
        else:
            yield torch.autocast(device_type="cuda", dtype=spec.autocast_dtype, enabled=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = original_matmul
        torch.backends.cudnn.allow_tf32 = original_cudnn
        torch.set_float32_matmul_precision(original_precision)


@contextmanager
def activation_checkpoint_context(enabled: bool):
    original_history = pc_policy._HISTORY_ENCODER_CHECKPOINT_MIN_TOKENS
    original_policy = pc_policy._POLICY_CHECKPOINT_MIN_BATCH
    try:
        if not enabled:
            pc_policy._HISTORY_ENCODER_CHECKPOINT_MIN_TOKENS = 10**30
            pc_policy._POLICY_CHECKPOINT_MIN_BATCH = 10**30
        yield
    finally:
        pc_policy._HISTORY_ENCODER_CHECKPOINT_MIN_TOKENS = original_history
        pc_policy._POLICY_CHECKPOINT_MIN_BATCH = original_policy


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
        current_dim=(PC_SIDE_CHANNEL_DIM if bool(pc["actor_current_encoder_enabled"]) else 0),
        short_window=int(history["short_window"]),
        long_window=int(history["long_window"]),
        command_dim=int(pc["actor_command_dim"]),
        history_path_dim=int(pc.get("history_path_dim", pc["path_dim"]) or 0),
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
    if not isinstance(payload.get("pc"), dict) or not isinstance(payload.get("history"), dict):
        raise ValueError("precision profiling requires a PC config with history")
    return payload


def build_precision_policy(training_config_path: Path, *, device: torch.device) -> PCActorCritic:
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
        bc_path_dim=int(pc["bc_path_dim"]),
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
    payload = _load_config_payload(training_config_path)
    pc = payload["pc"]
    actor_dim, critic_dim, action_dim = infer_pc_policy_dims(training_config_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    metadata = validate_pc_checkpoint_metadata(
        checkpoint,
        expected_actor_observation_dim=actor_dim,
        expected_critic_observation_dim=critic_dim,
        expected_schema_hash=pc_schema_hash(
            path_dim=int(pc["path_dim"]),
            critic_path_dim=int(pc["critic_path_dim"]),
            dade_history_mode=str(pc["dade_history_mode"]),
            actor_command_dim=int(pc["actor_command_dim"]),
            critic_command_dim=int(pc["critic_command_dim"]),
            history_path_dim=int(pc.get("history_path_dim", pc["path_dim"])),
            actor_current_encoder_enabled=bool(pc["actor_current_encoder_enabled"]),
        ),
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


def _flat_parameters(policy: torch.nn.Module) -> Tensor:
    return torch.cat([parameter.detach().reshape(-1) for parameter in policy.parameters()])


def _bounded_cosine(value: float) -> float | None:
    if not math.isfinite(value):
        return None
    return max(-1.0, min(1.0, float(value)))


def _all_finite(values: tuple[Tensor, ...]) -> bool:
    return all(bool(torch.isfinite(value).all()) for value in values)


def _update_direction_cosine(left: Tensor, right: Tensor) -> float | None:
    if not _all_finite((left, right)):
        return None
    if (
        float(torch.linalg.vector_norm(left)) == 0.0
        or float(torch.linalg.vector_norm(right)) == 0.0
    ):
        return None
    value = torch.nn.functional.cosine_similarity(
        left.reshape(1, -1), right.reshape(1, -1), dim=1
    ).item()
    return _bounded_cosine(float(value))


def _max_abs_difference(left: Tensor, right: Tensor) -> float | None:
    if left.shape != right.shape or not _all_finite((left, right)):
        return None
    return float(torch.max(torch.abs(left - right)))


def _grad_scaler_step_skipped(
    *, enabled: bool, scale_before: float | None, scale_after: float | None
) -> bool:
    return bool(
        enabled
        and scale_before is not None
        and scale_after is not None
        and scale_after < scale_before
    )


def _precision_state(
    spec: PrecisionModeSpec,
    device: torch.device,
    *,
    autocast_enabled: bool,
    scaler_enabled: bool,
    scaler_start: float | None,
) -> dict[str, object]:
    return {
        "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "autocast_enabled": autocast_enabled,
        "autocast_dtype": (
            str(spec.autocast_dtype)
            if autocast_enabled and device.type == "cuda" and spec.autocast_dtype is not None
            else None
        ),
        "grad_scaler_enabled": scaler_enabled,
        "grad_scaler_scale_start": scaler_start,
    }


def _update_once(
    *,
    policy: torch.nn.Module,
    batch: PrecisionBatch,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    autocast_context,
    device: torch.device,
) -> tuple[_UpdateMetrics, float | None, bool]:
    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    optimizer.zero_grad(set_to_none=True)
    synchronize()
    started = time.perf_counter()
    pc_policy = cast(PCActorCritic, policy)
    with autocast_context:
        predicted_action = pc_policy.act_inference(batch.actor_obs)
        predicted_value = pc_policy.evaluate(batch.critic_obs)
        actor_loss = (predicted_action - batch.actor_target).pow(2).mean()
        critic_loss = (predicted_value - batch.critic_target).pow(2).mean()
        loss = actor_loss + critic_loss
        autocast_enabled = torch.is_autocast_enabled(device.type)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    scale_before = float(scaler.get_scale()) if scaler.is_enabled() else None
    scaler.step(optimizer)
    scaler.update()
    synchronize()
    duration_ms = 1000.0 * (time.perf_counter() - started)
    scale_after = float(scaler.get_scale()) if scaler.is_enabled() else None

    gradients = tuple(
        parameter.grad.detach() for parameter in policy.parameters() if parameter.grad is not None
    )
    outputs = (predicted_action.detach(), predicted_value.detach())
    losses = (actor_loss.detach(), critic_loss.detach(), loss.detach())
    parameters = tuple(parameter.detach() for parameter in policy.parameters())
    metrics = _UpdateMetrics(
        actor_output=predicted_action.detach().cpu(),
        critic_value=predicted_value.detach().cpu(),
        actor_loss=float(actor_loss.detach()),
        critic_loss=float(critic_loss.detach()),
        outputs_finite=_all_finite(outputs),
        losses_finite=_all_finite(losses),
        gradients_finite=_all_finite(gradients),
        parameters_finite=_all_finite(parameters),
        autocast_enabled=autocast_enabled,
        duration_ms=duration_ms,
    )
    skipped = _grad_scaler_step_skipped(
        enabled=scaler.is_enabled(), scale_before=scale_before, scale_after=scale_after
    )
    return metrics, scale_after, skipped


def run_precision_benchmark(
    *,
    policy: torch.nn.Module,
    batch: PrecisionBatch,
    spec: PrecisionModeSpec,
    device: torch.device,
    warmup: int,
    repeats: int,
    activation_checkpoint: bool,
) -> dict:
    if warmup < 0 or repeats <= 0:
        raise ValueError("warmup must be nonnegative and repeats must be positive")
    initial_state = {key: value.detach().clone() for key, value in policy.state_dict().items()}
    original_parameters = _flat_parameters(policy).detach().cpu()
    fp32_scaler = torch.amp.GradScaler("cuda", enabled=False)
    policy.load_state_dict(initial_state)
    policy.train()
    fp32_optimizer = torch.optim.Adam(policy.parameters(), lr=1.0e-5)
    with activation_checkpoint_context(activation_checkpoint):
        with precision_context(precision_mode_spec(PrecisionMode.FP32), device) as fp32_autocast:
            fp32_reference, _, _ = _update_once(
                policy=policy,
                batch=batch,
                optimizer=fp32_optimizer,
                scaler=fp32_scaler,
                autocast_context=fp32_autocast,
                device=device,
            )
    fp32_update = _flat_parameters(policy).detach().cpu() - original_parameters
    fp32_reference_finite = all(
        (
            fp32_reference.outputs_finite,
            fp32_reference.losses_finite,
            fp32_reference.gradients_finite,
            fp32_reference.parameters_finite,
        )
    )
    reference_actor_output = fp32_reference.actor_output
    reference_critic_value = fp32_reference.critic_value
    reference_actor_loss = fp32_reference.actor_loss
    reference_critic_loss = fp32_reference.critic_loss
    policy.zero_grad(set_to_none=True)
    del fp32_optimizer, fp32_scaler, fp32_reference
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    elapsed_ms: list[float] = []
    peak_allocated = 0.0
    peak_reserved = 0.0
    checks = {
        "outputs_finite": True,
        "losses_finite": True,
        "gradients_finite": True,
        "parameters_finite": True,
    }
    scaler = torch.amp.GradScaler("cuda", enabled=spec.use_grad_scaler and device.type == "cuda")
    scaler_start = float(scaler.get_scale()) if scaler.is_enabled() else None
    scaler_end = scaler_start
    scaler_skips = 0
    scaler_scale_history: list[float] = []
    last_metrics: _UpdateMetrics | None = None
    precision_state: dict[str, object] | None = None
    mode_update = original_parameters.new_zeros(original_parameters.shape)

    with activation_checkpoint_context(activation_checkpoint):
        with precision_context(spec, device) as autocast_context:
            for run_index in range(warmup + repeats):
                policy.load_state_dict(initial_state)
                policy.train()
                optimizer = torch.optim.Adam(policy.parameters(), lr=1.0e-5)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                metrics, scaler_end, skipped = _update_once(
                    policy=policy,
                    batch=batch,
                    optimizer=optimizer,
                    scaler=scaler,
                    autocast_context=autocast_context,
                    device=device,
                )
                precision_state = _precision_state(
                    spec,
                    device,
                    autocast_enabled=metrics.autocast_enabled,
                    scaler_enabled=scaler.is_enabled(),
                    scaler_start=scaler_start,
                )
                if scaler_end is not None:
                    scaler_scale_history.append(scaler_end)
                scaler_skips += 1 if skipped else 0
                checks["outputs_finite"] &= metrics.outputs_finite
                checks["losses_finite"] &= metrics.losses_finite
                checks["gradients_finite"] &= metrics.gradients_finite
                checks["parameters_finite"] &= metrics.parameters_finite
                last_metrics = metrics
                mode_update = _flat_parameters(policy).detach().cpu() - original_parameters
                if run_index >= warmup:
                    elapsed_ms.append(metrics.duration_ms)
                if device.type == "cuda":
                    peak_allocated = max(
                        peak_allocated,
                        torch.cuda.max_memory_allocated(device) / 1024**2,
                    )
                    peak_reserved = max(
                        peak_reserved,
                        torch.cuda.max_memory_reserved(device) / 1024**2,
                    )
    if last_metrics is None or precision_state is None:
        raise RuntimeError("precision benchmark produced no update metrics")
    update_cosine = _update_direction_cosine(mode_update, fp32_update)
    actor_output_difference = _max_abs_difference(last_metrics.actor_output, reference_actor_output)
    critic_value_difference = _max_abs_difference(last_metrics.critic_value, reference_critic_value)
    numeric_checks: dict[str, object] = {
        **checks,
        "fp32_reference_finite": fp32_reference_finite,
        "grad_scaler_skipped_updates": scaler_skips,
    }
    finite = all(checks.values()) and fp32_reference_finite and scaler_skips == 0
    ordered = sorted(elapsed_ms)
    p95_index = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    precision_state.update(
        {
            "grad_scaler_scale_end": scaler_end,
            "grad_scaler_scale_history": scaler_scale_history,
        }
    )
    return {
        "mode": spec.mode.value,
        "median_ms": statistics.median(elapsed_ms),
        "p95_ms": ordered[p95_index],
        "peak_allocated_mib": peak_allocated,
        "peak_reserved_mib": peak_reserved,
        "finite": finite,
        "numeric_checks": numeric_checks,
        "actor_loss": last_metrics.actor_loss,
        "critic_loss": last_metrics.critic_loss,
        "actor_loss_abs_diff_vs_fp32": abs(last_metrics.actor_loss - reference_actor_loss),
        "critic_loss_abs_diff_vs_fp32": abs(last_metrics.critic_loss - reference_critic_loss),
        "actor_output_max_abs_diff_vs_fp32": actor_output_difference,
        "critic_value_max_abs_diff_vs_fp32": critic_value_difference,
        "update_direction_cosine_vs_fp32": update_cosine,
        "precision_state": precision_state,
    }


__all__ = [
    "LoadedPrecisionPolicy",
    "PrecisionBatch",
    "PrecisionMode",
    "PrecisionModeSpec",
    "activation_checkpoint_context",
    "build_precision_policy",
    "infer_pc_policy_dims",
    "load_precision_policy",
    "make_precision_batch",
    "precision_context",
    "precision_mode_spec",
    "run_precision_benchmark",
]
