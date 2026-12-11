import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import pytest
import torch


def _load_cli():
    path = Path("scripts/profile_pc_ppo_precision.py")
    spec = importlib.util.spec_from_file_location("profile_pc_ppo_precision", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_defaults_and_profile_flag() -> None:
    module = _load_cli()
    args = module.build_parser().parse_args(
        [
            "--training-config",
            "config.json",
            "--checkpoint",
            "model.pt",
            "--mode",
            "fp32_baseline",
            "--output",
            "out",
        ]
    )
    assert args.warmup == 1
    assert args.repeats == 5
    assert args.activation_checkpoint is True
    assert args.profile is False


def test_cli_rejects_unknown_precision_mode() -> None:
    module = _load_cli()
    with pytest.raises(SystemExit):
        module.build_parser().parse_args(
            [
                "--training-config",
                "config.json",
                "--checkpoint",
                "model.pt",
                "--mode",
                "fp8",
                "--output",
                "out",
            ]
        )


def test_environment_manifest_records_mode_and_capture_point(tmp_path: Path) -> None:
    module = _load_cli()
    config = tmp_path / "config.json"
    checkpoint = tmp_path / "checkpoint.pt"
    config.write_text("{}", encoding="utf-8")
    checkpoint.write_bytes(b"weights")
    payload = module._environment_payload(
        Namespace(
            mode="tf32",
            training_config=config,
            checkpoint=checkpoint,
        ),
        torch.device("cpu"),
    )

    assert payload["mode"] == "tf32"
    assert payload["precision_state_captured_at"] == "process_start_before_mode_context"
    assert payload["matmul_allow_tf32"] is torch.backends.cuda.matmul.allow_tf32


def test_cli_returns_failure_after_writing_nonfinite_summary(monkeypatch, tmp_path: Path) -> None:
    from types import SimpleNamespace

    module = _load_cli()
    config = tmp_path / "config.json"
    checkpoint = tmp_path / "checkpoint.pt"
    output = tmp_path / "profile"
    config.write_text("{}", encoding="utf-8")
    checkpoint.write_bytes(b"weights")
    monkeypatch.setattr(
        module,
        "load_precision_policy",
        lambda **kwargs: SimpleNamespace(
            policy=object(), actor_obs_dim=5, critic_obs_dim=6, action_dim=3
        ),
    )
    monkeypatch.setattr(module, "make_precision_batch", lambda **kwargs: object())
    monkeypatch.setattr(
        module,
        "run_precision_benchmark",
        lambda **kwargs: {"mode": "fp16_autocast_scaled", "finite": False},
    )

    result = module.main(
        [
            "--training-config",
            str(config),
            "--checkpoint",
            str(checkpoint),
            "--mode",
            "fp16_autocast_scaled",
            "--device",
            "cpu",
            "--output",
            str(output),
        ]
    )

    assert result == 1
    assert json.loads((output / "summary.json").read_text(encoding="utf-8"))["finite"] is False
