import importlib.util
import sys
from pathlib import Path

import pytest


def _load_queue():
    path = Path("scripts/wait_pc_ppo_precision_gpus.py")
    spec = importlib.util.spec_from_file_location("wait_pc_ppo_precision_gpus", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_select_idle_gpus_excludes_busy_and_low_memory() -> None:
    module = _load_queue()
    rows = [
        module.GpuState(0, "GPU-0", 23_000),
        module.GpuState(1, "GPU-1", 23_000),
        module.GpuState(2, "GPU-2", 10_000),
        module.GpuState(3, "GPU-3", 23_000),
        module.GpuState(4, "GPU-4", 23_000),
    ]
    assert module.select_idle_gpus(rows, {"GPU-1"}, count=3, min_free_mib=22_000) == [
        0,
        3,
        4,
    ]
    with pytest.raises(ValueError):
        module.select_idle_gpus(rows, {"GPU-0", "GPU-1"}, count=4, min_free_mib=22_000)


def test_select_idle_gpus_can_allow_shared_busy_gpu() -> None:
    module = _load_queue()
    rows = [module.GpuState(6, "GPU-6", 20_500)]
    assert module.select_idle_gpus(
        rows,
        {"GPU-6"},
        count=1,
        min_free_mib=20_000,
        allow_shared=True,
    ) == [6]


def test_matrix_command_uses_selected_gpu_ids() -> None:
    module = _load_queue()
    command = module.build_matrix_command(
        python="/venv/python",
        matrix_script=Path("matrix.py"),
        training_config=Path("config.json"),
        checkpoint=Path("model.pt"),
        matrix=Path("matrix.json"),
        gpu_ids=[2, 3, 5, 6],
        batch_size=49152,
        warmup=1,
        repeats=5,
        output_root=Path("runs"),
    )
    assert command[command.index("--gpu-ids") + 1] == "2,3,5,6"
    assert command[command.index("--batch-size") + 1] == "49152"


def test_single_mode_command_uses_selected_gpu() -> None:
    module = _load_queue()
    command = module.build_single_mode_command(
        python="/venv/python",
        profile_script=Path("profile.py"),
        training_config=Path("config.json"),
        checkpoint=Path("model.pt"),
        mode="bf16_autocast",
        device="cuda:6",
        batch_size=49152,
        warmup=1,
        repeats=5,
        output=Path("runs/bf16_autocast"),
    )
    assert command[command.index("--mode") + 1] == "bf16_autocast"
    assert command[command.index("--device") + 1] == "cuda:6"
    assert command[command.index("--output") + 1] == "runs/bf16_autocast"
