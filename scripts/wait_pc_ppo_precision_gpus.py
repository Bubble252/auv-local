"""Wait for enough idle GPUs, then launch the Goal196 precision matrix."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class GpuState:
    index: int
    uuid: str
    free_mib: int


def select_idle_gpus(
    rows: list[GpuState],
    busy_uuids: set[str],
    *,
    count: int,
    min_free_mib: int,
    allow_shared: bool = False,
) -> list[int]:
    selected = [
        row.index
        for row in rows
        if (allow_shared or row.uuid not in busy_uuids) and row.free_mib >= min_free_mib
    ][:count]
    if len(selected) < count:
        raise ValueError(f"need {count} idle GPUs, found {len(selected)}")
    return selected


def build_matrix_command(
    *,
    python: str,
    matrix_script: Path,
    training_config: Path,
    checkpoint: Path,
    matrix: Path,
    gpu_ids: list[int],
    batch_size: int,
    warmup: int,
    repeats: int,
    output_root: Path,
) -> list[str]:
    return [
        python,
        str(matrix_script),
        "--training-config",
        str(training_config),
        "--checkpoint",
        str(checkpoint),
        "--matrix",
        str(matrix),
        "--gpu-ids",
        ",".join(str(value) for value in gpu_ids),
        "--batch-size",
        str(batch_size),
        "--warmup",
        str(warmup),
        "--repeats",
        str(repeats),
        "--output-root",
        str(output_root),
    ]


def build_single_mode_command(
    *,
    python: str,
    profile_script: Path,
    training_config: Path,
    checkpoint: Path,
    mode: str,
    device: str,
    batch_size: int,
    warmup: int,
    repeats: int,
    output: Path,
) -> list[str]:
    return [
        python,
        str(profile_script),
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


def read_gpu_state() -> tuple[list[GpuState], set[str]]:
    gpu_output = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.free",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    app_output = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid",
            "--format=csv,noheader",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    rows = []
    for line in gpu_output.splitlines():
        index, uuid, free = (part.strip() for part in line.split(",", 2))
        rows.append(GpuState(int(index), uuid, int(free)))
    busy = {line.strip() for line in app_output.splitlines() if line.strip()}
    return rows, busy


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--profile-script", type=Path, required=True)
    parser.add_argument("--training-config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=49152)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--min-free-mib", type=int, default=22_000)
    parser.add_argument("--gpu-count", type=int, default=1)
    parser.add_argument("--allow-shared", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--timeout-hours", type=float, default=24.0)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    status_path = args.output_root / "queue_status.json"
    deadline = time.monotonic() + args.timeout_hours * 3600.0
    attempt = 0
    while time.monotonic() < deadline:
        attempt += 1
        rows, busy = read_gpu_state()
        status = {
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "attempt": attempt,
            "gpus": [row.__dict__ for row in rows],
            "busy_uuids": sorted(busy),
            "min_free_mib": args.min_free_mib,
            "allow_shared": args.allow_shared,
            "state": "WAITING",
        }
        try:
            gpu_ids = select_idle_gpus(
                rows,
                busy,
                count=args.gpu_count,
                min_free_mib=args.min_free_mib,
                allow_shared=args.allow_shared,
            )
        except ValueError as error:
            status["reason"] = str(error)
            status_path.write_text(
                json.dumps(status, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            time.sleep(args.poll_seconds)
            continue

        matrix_payload = json.loads(args.matrix.read_text(encoding="utf-8"))
        modes = [entry["name"] for entry in matrix_payload["modes"]]
        status["state"] = "RUNNING"
        status["gpu_ids"] = gpu_ids
        status["mode_return_codes"] = {}
        status_path.write_text(
            json.dumps(status, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        for mode in modes:
            command = build_single_mode_command(
                python=args.python,
                profile_script=args.profile_script,
                training_config=args.training_config,
                checkpoint=args.checkpoint,
                mode=mode,
                device=f"cuda:{gpu_ids[0]}",
                batch_size=args.batch_size,
                warmup=args.warmup,
                repeats=args.repeats,
                output=args.output_root / mode,
            )
            return_code = subprocess.run(command, check=False).returncode
            status["mode_return_codes"][mode] = return_code
            status_path.write_text(
                json.dumps(status, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        status["state"] = "COMPLETED"
        status_path.write_text(
            json.dumps(status, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return 0 if all(code == 0 for code in status["mode_return_codes"].values()) else 1

    status_path.write_text(
        json.dumps(
            {
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "state": "TIMED_OUT",
                "attempts": attempt,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
