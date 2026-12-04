"""Precision-mode contracts and isolated policy profiling helpers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch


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


_SPECS = {
    PrecisionMode.FP32: PrecisionModeSpec(PrecisionMode.FP32, False, None, False),
    PrecisionMode.TF32: PrecisionModeSpec(PrecisionMode.TF32, True, None, False),
    PrecisionMode.BF16: PrecisionModeSpec(
        PrecisionMode.BF16, False, torch.bfloat16, False
    ),
    PrecisionMode.FP16: PrecisionModeSpec(
        PrecisionMode.FP16, False, torch.float16, True
    ),
}


def precision_mode_spec(mode: PrecisionMode | str) -> PrecisionModeSpec:
    try:
        parsed = PrecisionMode(mode)
    except ValueError as error:
        raise ValueError(f"unknown precision mode: {mode!r}") from error
    return _SPECS[parsed]


__all__ = ["PrecisionMode", "PrecisionModeSpec", "precision_mode_spec"]
