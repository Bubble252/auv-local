import importlib.util
from pathlib import Path

import pytest


def _load_matrix():
    path = Path("scripts/run_pc_ppo_precision_matrix.py")
    spec = importlib.util.spec_from_file_location("run_pc_ppo_precision_matrix", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_assign_matrix_gpus_requires_unique_assignment() -> None:
    module = _load_matrix()
    assert module.assign_matrix_gpus(4, [1, 2, 3, 4]) == [1, 2, 3, 4]
    with pytest.raises(ValueError):
        module.assign_matrix_gpus(4, [1, 2, 3])
    with pytest.raises(ValueError):
        module.assign_matrix_gpus(4, [1, 1, 2, 3])


def test_build_profile_command_binds_one_mode_and_gpu() -> None:
    module = _load_matrix()
    command = module.build_profile_command(
        training_config=Path("config.json"),
        checkpoint=Path("model.pt"),
        mode="tf32",
        device="cuda:2",
        batch_size=128,
        warmup=1,
        repeats=2,
        output=Path("out"),
    )
    assert command[1].endswith("profile_pc_ppo_precision.py")
    assert command[command.index("--mode") + 1] == "tf32"
    assert command[command.index("--device") + 1] == "cuda:2"
    assert command[command.index("--output") + 1] == "out"
