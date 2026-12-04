import importlib.util
from pathlib import Path

import pytest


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
