"""Profile one frozen PC policy update under one precision mode."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

import torch

from auv_lowlevel.base_controller import sha256_file
from auv_lowlevel.batch.precision_profile import (
    PrecisionMode,
    load_precision_policy,
    make_precision_batch,
    precision_mode_spec,
    run_precision_benchmark,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=[mode.value for mode in PrecisionMode], required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=49152)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--activation-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _environment_payload(args: argparse.Namespace, device: torch.device) -> dict[str, object]:
    gpu_name = None
    if device.type == "cuda":
        gpu_name = torch.cuda.get_device_name(device)
    return {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": gpu_name,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "precision_state_captured_at": "process_start_before_mode_context",
        "mode": args.mode,
        "training_config": str(args.training_config),
        "training_config_sha256": sha256_file(args.training_config),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    environment_payload = _environment_payload(args, device)
    loaded = load_precision_policy(
        training_config_path=args.training_config,
        checkpoint_path=args.checkpoint,
        device=device,
    )
    batch = make_precision_batch(
        actor_obs_dim=loaded.actor_obs_dim,
        critic_obs_dim=loaded.critic_obs_dim,
        action_dim=loaded.action_dim,
        batch_size=args.batch_size,
        device=device,
        seed=86201,
    )
    spec = precision_mode_spec(args.mode)

    if args.profile:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(
            activities=activities, record_shapes=True, profile_memory=True
        ) as profiler:
            result = run_precision_benchmark(
                policy=loaded.policy,
                batch=batch,
                spec=spec,
                device=device,
                warmup=args.warmup,
                repeats=args.repeats,
                activation_checkpoint=args.activation_checkpoint,
            )
        profiler.export_chrome_trace(str(args.output / "profiler_trace.json"))
    else:
        result = run_precision_benchmark(
            policy=loaded.policy,
            batch=batch,
            spec=spec,
            device=device,
            warmup=args.warmup,
            repeats=args.repeats,
            activation_checkpoint=args.activation_checkpoint,
        )

    result.update(
        {
            "batch_size": args.batch_size,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "activation_checkpoint": args.activation_checkpoint,
            "device": args.device,
        }
    )
    (args.output / "summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output / "environment.json").write_text(
        json.dumps(environment_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (args.output / "command.txt").write_text(
        shlex.join([sys.executable, *sys.argv]) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result.get("finite") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
