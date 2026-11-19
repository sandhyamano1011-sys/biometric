"""Controlled, reproducible image degradations for robustness experiments (Step 12).

Every function returns a NEW uint8 RGB array and never modifies its input, so originals are
always preserved. Random noise is seeded from (experiment seed, image hash, condition name), so
re-running an experiment gives byte-identical degraded images.

The degradation is applied to the WHOLE captured image before face detection, which mimics a
poor capture: detection itself may then fail, and that failure is part of the result.

Default conditions (provisional, chosen to span mild to strong degradation; not calibrated to
any camera):
    original
    blur_sigma2, blur_sigma4             Gaussian blur, sigma in pixels
    dark_0.4, dark_0.2                   pixel values multiplied by the factor
    overexposed_1.8, overexposed_2.5     pixel values multiplied by the gain, then clipped at 255
    low_contrast_0.4, low_contrast_0.2   values pulled towards the image mean by the factor
    lowres_0.5, lowres_0.25              image downscaled by the factor (kept small: fewer face pixels)
    noise_sigma15, noise_sigma30         additive Gaussian noise, sigma in grey levels
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class Condition:
    name: str
    kind: str          # original, blur, dark, overexposed, low_contrast, lowres, noise
    level: float = 0.0  # meaning depends on kind (see module docstring)

    def to_dict(self) -> Dict:
        return asdict(self)


DEFAULT_CONDITIONS: List[Condition] = [
    Condition("original", "original"),
    Condition("blur_sigma2", "blur", 2.0), Condition("blur_sigma4", "blur", 4.0),
    Condition("dark_0.4", "dark", 0.4), Condition("dark_0.2", "dark", 0.2),
    Condition("overexposed_1.8", "overexposed", 1.8), Condition("overexposed_2.5", "overexposed", 2.5),
    Condition("low_contrast_0.4", "low_contrast", 0.4), Condition("low_contrast_0.2", "low_contrast", 0.2),
    Condition("lowres_0.5", "lowres", 0.5), Condition("lowres_0.25", "lowres", 0.25),
    Condition("noise_sigma15", "noise", 15.0), Condition("noise_sigma30", "noise", 30.0),
]
KINDS = ("original", "blur", "dark", "overexposed", "low_contrast", "lowres", "noise")


def condition_by_name(name: str, conditions: Optional[List[Condition]] = None) -> Condition:
    for c in conditions or DEFAULT_CONDITIONS:
        if c.name == name:
            return c
    raise KeyError(f"Unknown degradation condition '{name}'.")


def noise_seed(seed: int, image_id: str, condition: str) -> int:
    """Deterministic 64-bit seed for one (experiment, image, condition)."""
    h = hashlib.sha256(f"{seed}|{image_id}|{condition}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def degrade(rgb: np.ndarray, cond: Condition, seed: int = 0, image_id: str = "") -> np.ndarray:
    """Apply one degradation. Returns a new uint8 (H, W, 3) array; the input is untouched.

    Raises:
        ValueError: for an invalid image or condition.
    """
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        raise ValueError("degrade() expects a non-empty uint8 RGB array of shape (H, W, 3).")
    if cond.kind not in KINDS:
        raise ValueError(f"Unknown degradation kind '{cond.kind}'.")
    img = rgb.astype(np.float32)
    k, lv = cond.kind, float(cond.level)
    if k == "original":
        out = img
    elif k == "blur":
        if lv <= 0:
            raise ValueError("blur sigma must be positive.")
        out = cv2.GaussianBlur(img, (0, 0), lv)
    elif k == "dark":
        if not 0 < lv < 1:
            raise ValueError("dark factor must be in (0, 1).")
        out = img * lv
    elif k == "overexposed":
        if lv <= 1:
            raise ValueError("overexposure gain must be above 1.")
        out = img * lv
    elif k == "low_contrast":
        if not 0 < lv < 1:
            raise ValueError("contrast factor must be in (0, 1).")
        mean = img.mean(axis=(0, 1), keepdims=True)
        out = mean + (img - mean) * lv
    elif k == "lowres":
        if not 0 < lv < 1:
            raise ValueError("resolution factor must be in (0, 1).")
        h, w = rgb.shape[:2]
        size = (max(1, int(round(w * lv))), max(1, int(round(h * lv))))
        return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    else:  # noise
        if lv <= 0:
            raise ValueError("noise sigma must be positive.")
        rng = np.random.default_rng(noise_seed(seed, image_id, cond.name))
        out = img + rng.normal(0.0, lv, img.shape).astype(np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def degradation_record(rgb_before: np.ndarray, rgb_after: np.ndarray, cond: Condition) -> Dict:
    """Parameters and simple measured effects of a degradation (for the experiment log)."""
    return {
        **cond.to_dict(),
        "size_before": list(rgb_before.shape[:2]),
        "size_after": list(rgb_after.shape[:2]),
        "mean_before": float(rgb_before.mean()),
        "mean_after": float(rgb_after.mean()),
        "clipped_white_share": float(np.mean(rgb_after == 255)),
        "clipped_black_share": float(np.mean(rgb_after == 0)),
    }
