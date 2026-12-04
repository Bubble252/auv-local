import json
from pathlib import Path

import pytest
import torch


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


def test_precision_mode_specs_are_explicit() -> None:
    from auv_lowlevel.batch.precision_profile import precision_mode_spec

    assert precision_mode_spec("tf32").enable_tf32 is True
    assert precision_mode_spec("bf16_autocast").autocast_dtype == torch.bfloat16
    assert precision_mode_spec("bf16_autocast").use_grad_scaler is False
    assert precision_mode_spec("fp16_autocast_scaled").autocast_dtype == torch.float16
    assert precision_mode_spec("fp16_autocast_scaled").use_grad_scaler is True
    with pytest.raises(ValueError):
        precision_mode_spec("fp8")
