import json
from pathlib import Path


def test_precision_matrix_has_frozen_mode_order() -> None:
    payload = json.loads(
        Path("configs/goal196/precision_profile_matrix.json").read_text(encoding="utf-8")
    )
    assert [entry["name"] for entry in payload["modes"]] == [
        "fp32_baseline",
        "tf32",
        "bf16_autocast",
        "fp16_autocast_scaled",
    ]
