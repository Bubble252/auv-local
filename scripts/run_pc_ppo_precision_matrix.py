"""Run Goal196 precision modes in parallel on distinct GPUs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Sequence


def assign_matrix_gpus(mode_count: int, gpu_ids: Sequence[int]) -> list[int]:
    if len(gpu_ids) < mode_count:
        raise ValueError("not enough GPU ids for precision modes")
    selected = list(gpu_ids[:mode_count])
    if len(set(selected)) != len(selected):
        raise ValueError("GPU ids must be unique")
    return selected


def build_profile_command(
    *,
    training_config: Path,
    checkpoint: Path,
    mode: str,
    device: str,
    batch_size: int,
    warmup: int,
    repeats: int,
    output: Path,
) -> list[str]:
    script = Path(__file__).with_name("profile_pc_ppo_precision.py")
    return [
        sys.executable,
        str(script),
        "--training-config",
        str(training_config),
        "--checkpoint",
        str(checkpoint),
        "--mode",
        mode,
        "--device",
        device,
        "--batch-size",
        str(batch_size),
        "--warmup",
        str(warmup),
        "--repeats",
        str(repeats),
        "--activation-checkpoint",
        "--output",
        str(output),
    ]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--gpu-ids", required=True)
    parser.add_argument("--batch-size", type=int, default=49152)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def _gpu_snapshot(path: Path) -> None:
    fields = "index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,clocks.sm"
    result = subprocess.run(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
    )
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader"],
        check=True,
        capture_output=True,
        text=True,
    )
    path.write_text(
        result.stdout
        + "\nCOMPUTE_APPS\n"
        + apps.stdout,
        encoding="utf-8",
    )


def main() -> int:
    args = _parse_args()
    payload = json.loads(args.matrix.read_text(encoding="utf-8"))
    modes = [entry["name"] for entry in payload["modes"]]
    gpu_ids = [int(value) for value in args.gpu_ids.split(",") if value.strip()]
    selected_gpus = assign_matrix_gpus(len(modes), gpu_ids)
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}-goal196"
    root = args.output_root / run_id
    root.mkdir(parents=True, exist_ok=False)
    _gpu_snapshot(root / "gpu_before.txt")

    processes: list[tuple[str, subprocess.Popen[str]]] = []
    for mode, gpu_id in zip(modes, selected_gpus, strict=True):
        output = root / mode
        command = build_profile_command(
            training_config=args.training_config.resolve(),
            checkpoint=args.checkpoint.resolve(),
            mode=mode,
            device=f"cuda:{gpu_id}",
            batch_size=args.batch_size,
            warmup=args.warmup,
            repeats=args.repeats,
            output=output,
        )
        process = subprocess.Popen(command, text=True)
        processes.append((mode, process))

    results = {}
    for mode, process in processes:
        results[mode] = process.wait()
    _gpu_snapshot(root / "gpu_after.txt")
    (root / "matrix_summary.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "modes": modes,
                "gpu_ids": selected_gpus,
                "return_codes": results,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0 if all(code == 0 for code in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
