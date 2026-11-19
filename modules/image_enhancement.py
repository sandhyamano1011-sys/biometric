"""Adaptive image enhancement for face crops (OpenCV + NumPy, CPU only).

What this module does:
    Applies mild, classical fixes (denoise, gamma, CLAHE, sharpen) to a face
    crop, choosing only the ones the Step 4 quality measurements point to.

What it does NOT do:
    - It cannot recover facial detail that was never captured. Blur, noise,
      clipping and low resolution destroy information. Enhancement only changes
      how the remaining pixels look.
    - It does not use super-resolution or any downloaded model.
    - It does not decide who a person is, and a poor-quality image is never a
      reason to call someone "unknown". It does not touch detection, FaceNet or
      the enrollment files.
    - It does NOT guarantee better recognition. Better-looking pixels or better
      quality numbers may still give worse embeddings. Nothing here has been
      tested against recognition accuracy yet.

The original image is never modified. Every result keeps a read-only copy of
the original next to the enhanced image, plus a record of what was applied.

Image conventions (same as image_quality.py):
    uint8 NumPy arrays, (H, W) gray, (H, W, 1) gray, or (H, W, 3) color with an
    explicit color_order of "RGB" (default) or "BGR". PIL images are treated as
    RGB. The output has the same shape, dtype and color order as the input.

Error handling:
    The low-level apply_* functions raise ValueError for invalid input.
    enhance_adaptive() and enhance_faces_in_image() never raise: they return a
    result with `error` set.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

import config
from modules.face_detection import Face, ImageInput, detect_faces, load_image
from modules.image_quality import (
    POOR,
    QualityResult,
    assess_image_quality,
    crop_face_region,
)

logger = logging.getLogger(__name__)

LIMITATION_NOTE = (
    "Enhancement cannot recover facial information that was never captured, "
    "and it may not improve recognition."
)


# ------------------------------------------------------------ result types
@dataclass
class EnhancementStep:
    """One enhancement method that was applied."""

    name: str  # "denoise", "gamma", "clahe" or "sharpen"
    params: Dict[str, Any]
    reason: str


@dataclass
class EnhancementResult:
    """Outcome of adaptive enhancement for one face crop.

    Attributes:
        original: Read-only copy of the input. Never altered.
        enhanced: Separate output image (same shape/dtype/color order). Equal to
            the original if no method was applied.
        steps: Methods applied, in order, with parameters and reasons.
        notes: Explanations, including why methods were skipped.
        quality_before: Step 4 measurements of the original.
        quality_after: Step 4 measurements of the enhanced image (None if
            nothing was applied). Different numbers do NOT prove better
            recognition.
        estimated_noise_sigma: Rough noise level of the original, in gray levels.
        color_order: "RGB" or "BGR" (for 3-channel images).
        limitation: Standing reminder about what enhancement cannot do.
        error: None on success, otherwise why the input could not be processed.
    """

    original: Optional[np.ndarray] = None
    enhanced: Optional[np.ndarray] = None
    steps: List[EnhancementStep] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    quality_before: Optional[QualityResult] = None
    quality_after: Optional[QualityResult] = None
    estimated_noise_sigma: Optional[float] = None
    color_order: str = "RGB"
    limitation: str = LIMITATION_NOTE
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def was_enhanced(self) -> bool:
        """True if at least one method changed the image."""
        return len(self.steps) > 0

    @property
    def methods_applied(self) -> List[str]:
        return [s.name for s in self.steps]

    def get_image(self, use_enhanced: bool = True) -> Optional[np.ndarray]:
        """Pick the original or the enhanced image (for Step 6 comparisons).

        Returns a copy, so callers cannot change the stored arrays.
        """
        img = self.enhanced if use_enhanced and self.enhanced is not None else self.original
        return None if img is None else img.copy()


@dataclass
class FaceEnhancement:
    """Enhancement result for one detected face."""

    face: Face
    result: EnhancementResult


# ------------------------------------------------------------ validation
def _prepare(image: Any) -> Tuple[np.ndarray, bool]:
    """Check an input image.

    Returns:
        (array, was_single_channel_3d). The array is 2-D or (H, W, 3) uint8.
        The flag says the input was (H, W, 1), so callers can restore that shape.

    Raises:
        ValueError: For anything other than a non-empty uint8 gray/3-channel image.
    """
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"))
    if not isinstance(image, np.ndarray):
        raise ValueError(f"Unsupported image type: {type(image).__name__}")
    if image.size == 0:
        raise ValueError("Image is empty.")
    if image.dtype != np.uint8:
        raise ValueError(f"Image dtype must be uint8 (0-255), got {image.dtype}.")
    if image.ndim == 2:
        return image, False
    if image.ndim == 3 and image.shape[2] == 1:
        return image[:, :, 0], True
    if image.ndim == 3 and image.shape[2] == 3:
        return image, False
    raise ValueError(f"Unsupported image shape {image.shape}; expected (H,W), (H,W,1) or (H,W,3).")


def _check_order(color_order: str) -> str:
    order = str(color_order).upper()
    if order not in ("RGB", "BGR"):
        raise ValueError(f"color_order must be 'RGB' or 'BGR', got {color_order!r}.")
    return order


def _restore(arr: np.ndarray, was_3d_single: bool) -> np.ndarray:
    return arr[:, :, None] if was_3d_single else arr


def _on_luminance(arr: np.ndarray, order: str, fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Apply fn to the lightness channel only, leaving colors alone.

    Gray images are passed straight to fn. Color images are converted to LAB
    (L = lightness, A/B = color), fn changes L, and the result is converted back.
    """
    if arr.ndim == 2:
        return fn(arr)
    to_lab = cv2.COLOR_RGB2LAB if order == "RGB" else cv2.COLOR_BGR2LAB
    from_lab = cv2.COLOR_LAB2RGB if order == "RGB" else cv2.COLOR_LAB2BGR
    lab = cv2.cvtColor(np.ascontiguousarray(arr), to_lab)
    lab[:, :, 0] = fn(np.ascontiguousarray(lab[:, :, 0]))
    return cv2.cvtColor(lab, from_lab)


# -------------------------------------------------------- the four methods
def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: int = 8,
    color_order: str = "RGB",
) -> np.ndarray:
    """CLAHE: Contrast Limited Adaptive Histogram Equalization.

    Splits the image into small tiles and stretches the brightness range inside
    each tile, so dark and washed-out regions get more contrast. `clip_limit`
    caps how much each tile may be stretched (lower = gentler, less noise
    amplification). For color images only the lightness channel is changed, so
    colors are not shifted.

    Possible artifacts: amplified noise, visible tile patterns, harsh textures.

    Raises:
        ValueError: Invalid image or parameters.
    """
    if not (np.isfinite(clip_limit) and clip_limit > 0):
        raise ValueError("clip_limit must be a positive number.")
    if int(tile_grid) < 1:
        raise ValueError("tile_grid must be at least 1.")
    arr, single = _prepare(image)
    order = _check_order(color_order)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid)))
    return _restore(_on_luminance(arr, order, clahe.apply), single)


def apply_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    """Gamma correction: output = 255 * (input / 255) ** (1 / gamma).

    gamma > 1 brightens (good for underexposed images), gamma < 1 darkens (for
    overexposed images), gamma = 1 changes nothing. Dark and mid tones move the
    most. Pure black and pure white stay where they are.

    Possible artifacts: brightening lifts noise and can make shadows look
    gray; darkening cannot restore detail that was clipped to pure white.

    Raises:
        ValueError: Invalid image, or gamma not a positive finite number.
    """
    if not (np.isfinite(gamma) and gamma > 0):
        raise ValueError("gamma must be a positive, finite number.")
    arr, single = _prepare(image)
    table = np.clip(255.0 * (np.arange(256) / 255.0) ** (1.0 / gamma), 0, 255).round().astype(np.uint8)
    return _restore(cv2.LUT(np.ascontiguousarray(arr), table), single)


def apply_denoise(
    image: np.ndarray,
    strength: float = 3.0,
    method: str = "nlm",
    color_order: str = "RGB",
) -> np.ndarray:
    """Reduce noise while trying to keep facial detail.

    method="nlm": non-local means. Each pixel is averaged with pixels that have
        similar-looking neighbourhoods elsewhere in the image. Good at keeping
        edges. `strength` is the filter strength h (3 is gentle, above ~10 starts
        to wipe out skin texture).
    method="bilateral": averages nearby pixels of similar brightness. Faster,
        but can give a flat, "painted" look.

    Possible artifacts: waxy skin, lost fine detail such as pores or stubble.

    Raises:
        ValueError: Invalid image or parameters.
    """
    if not (np.isfinite(strength) and 0 < strength <= 30):
        raise ValueError("strength must be greater than 0 and at most 30.")
    method = str(method).lower()
    if method not in ("nlm", "bilateral"):
        raise ValueError("method must be 'nlm' or 'bilateral'.")
    arr, single = _prepare(image)
    order = _check_order(color_order)
    arr = np.ascontiguousarray(arr)

    if method == "bilateral":
        out = cv2.bilateralFilter(arr, d=5, sigmaColor=float(strength) * 8, sigmaSpace=5)
    elif arr.ndim == 2:
        out = cv2.fastNlMeansDenoising(arr, None, float(strength), 7, 21)
    else:
        bgr = arr[:, :, ::-1] if order == "RGB" else arr  # OpenCV's colored NLM expects BGR
        out = cv2.fastNlMeansDenoisingColored(np.ascontiguousarray(bgr), None, float(strength), float(strength), 7, 21)
        if order == "RGB":
            out = out[:, :, ::-1]
    return _restore(np.ascontiguousarray(out), single)


def apply_sharpen(
    image: np.ndarray,
    amount: float = 0.5,
    sigma: float = 1.0,
    color_order: str = "RGB",
) -> np.ndarray:
    """Mild sharpening with an unsharp mask.

    A blurred copy is subtracted from the image, and a fraction (`amount`) of the
    difference is added back. That boosts edges that already exist. It creates no
    new facial detail. For color images only lightness is sharpened.

    Possible artifacts: bright/dark halos along edges and amplified noise,
    especially with amount above ~1. A heavily blurred face stays blurred.

    Raises:
        ValueError: Invalid image or parameters.
    """
    if not (np.isfinite(amount) and 0 <= amount <= 2):
        raise ValueError("amount must be between 0 and 2.")
    if not (np.isfinite(sigma) and sigma > 0):
        raise ValueError("sigma must be a positive number.")
    arr, single = _prepare(image)
    order = _check_order(color_order)
    if amount == 0:
        return _restore(np.array(arr, copy=True), single)  # nothing to do; skip the LAB round trip

    def unsharp(channel: np.ndarray) -> np.ndarray:
        blur = cv2.GaussianBlur(channel, (0, 0), float(sigma))
        return cv2.addWeighted(channel, 1.0 + amount, blur, -amount, 0)

    return _restore(_on_luminance(arr, order, unsharp), single)


# ---------------------------------------------------- measurement helpers
def estimate_noise_sigma(image: np.ndarray, color_order: str = "RGB") -> float:
    """Rough noise level (standard deviation in gray levels, 0-255 scale).

    Applies a 3x3 high-pass filter that cancels smooth areas and straight edges,
    then takes the median absolute response. The median ignores the few strong
    edge pixels, so it mostly reflects noise. It is only an estimate: fine skin
    texture can also be counted as noise.

    Raises:
        ValueError: Invalid image, or smaller than 3x3.
    """
    arr, _ = _prepare(image)
    order = _check_order(color_order)
    if arr.ndim == 3:
        arr = cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2GRAY if order == "RGB" else cv2.COLOR_BGR2GRAY)
    if min(arr.shape) < 3:
        raise ValueError("Image must be at least 3x3 to estimate noise.")
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    resp = cv2.filter2D(arr.astype(np.float32), -1, kernel, borderType=cv2.BORDER_REFLECT)[1:-1, 1:-1]
    mad = float(np.median(np.abs(resp - np.median(resp))))
    return 1.4826 * mad / 6.0  # 6 = noise gain of this kernel


def choose_gamma(mean_brightness: float, target: float, gamma_min: float, gamma_max: float) -> float:
    """Gamma that would move the mean gray level to `target`, limited to a safe range.

    Solves 255 * (mean/255) ** (1/gamma) = target for gamma.
    """
    mean = float(np.clip(mean_brightness, 1.0, 254.0))
    gamma = np.log(mean / 255.0) / np.log(float(np.clip(target, 1.0, 254.0)) / 255.0)
    return float(np.clip(gamma, gamma_min, gamma_max))


# ---------------------------------------------------------- adaptive policy
def enhance_adaptive(
    image: np.ndarray,
    quality: Optional[QualityResult] = None,
    color_order: str = "RGB",
    params: Optional[Dict[str, Any]] = None,
    reassess: bool = True,
) -> EnhancementResult:
    """Choose and apply only the enhancement methods the quality data calls for.

    Selection logic (order of application: denoise, gamma, CLAHE, sharpen):
        denoise  if estimated noise > noise_sigma_denoise_above
        gamma    if brightness level is in act_on_levels (underexposed -> brighten,
                 overexposed -> darken), with gamma chosen to reach a target mean
        clahe    if contrast is still low (re-measured AFTER gamma, because
                 brightening often fixes contrast too)
        sharpen  if blur level is in act_on_levels
    Denoise and sharpen are skipped for very small crops. Low resolution is only
    reported (no super-resolution). If nothing is flagged, the image is returned
    unchanged. Thresholds and parameters come from config.ENHANCEMENT and
    config.QUALITY and are heuristic, not validated.

    Args:
        image: Face crop (uint8, see module docstring).
        quality: Step 4 QualityResult for this crop. Measured here if None.
        color_order: "RGB" or "BGR" for 3-channel arrays.
        params: Optional overrides for entries of config.ENHANCEMENT.
        reassess: Also measure quality of the enhanced image (quality_after).

    Returns:
        EnhancementResult. Never raises. The input array is never modified.
    """
    result = EnhancementResult(color_order=str(color_order).upper())
    try:
        arr, single = _prepare(image)
        order = _check_order(color_order)
    except ValueError as exc:
        result.error = str(exc)
        return result

    original = np.array(image if isinstance(image, np.ndarray) else arr, copy=True)
    original.setflags(write=False)
    result.original, result.color_order = original, order
    working = np.array(arr, copy=True)  # all edits happen on this copy

    p = dict(config.ENHANCEMENT)
    if params:
        p.update(params)
    enabled = set(p["enabled_methods"])
    act = set(p["act_on_levels"])

    if quality is None:
        quality = assess_image_quality(original, color_order=order)
    result.quality_before = quality
    if not quality.ok:
        result.error = f"Quality assessment failed: {quality.error}"
        result.enhanced = original.copy()
        return result

    height, width = working.shape[:2]
    if quality.blur_score is None:  # crop smaller than 3 px
        result.notes.append("Crop is too small to measure or enhance. Left unchanged.")
        result.enhanced = original.copy()
        return result

    detail_ok = min(height, width) >= p["min_side_for_detail_px"]
    if quality.resolution_status != "OK":
        result.notes.append(
            f"Low resolution ({width}x{height}). No super-resolution is used, so this cannot be fixed here."
        )
    if not detail_ok:
        result.notes.append("Crop is small: denoising and sharpening are skipped to avoid artifacts.")

    def record(name: str, reason: str, **step_params: Any) -> None:
        result.steps.append(EnhancementStep(name=name, params=step_params, reason=reason))

    # 1. Denoise (before anything that amplifies noise)
    try:
        sigma = estimate_noise_sigma(working, order)
        result.estimated_noise_sigma = sigma
    except ValueError:
        sigma = 0.0
    if "denoise" in enabled and detail_ok and sigma > p["noise_sigma_denoise_above"]:
        # Stronger filtering for noisier images, but within a cap that protects detail.
        strength = float(np.clip(p["denoise_sigma_factor"] * sigma, p["denoise_strength"], p["denoise_max_strength"]))
        working = apply_denoise(working, strength, p["denoise_method"], order)
        record("denoise", f"Estimated noise {sigma:.1f} is above {p['noise_sigma_denoise_above']}.",
               strength=round(strength, 2), method=p["denoise_method"])

    # 2. Gamma for brightness
    if "gamma" in enabled and quality.brightness_level in act and quality.brightness is not None:
        gamma = choose_gamma(quality.brightness, p["gamma_target_brightness"], p["gamma_min"], p["gamma_max"])
        if abs(gamma - 1.0) > p["gamma_skip_if_within"]:
            working = apply_gamma(working, gamma)
            record("gamma", f"Image is {quality.brightness_status.lower()} (mean {quality.brightness:.0f}).",
                   gamma=round(gamma, 3))
            if quality.brightness_status == "OVEREXPOSED":
                result.notes.append("Darkening cannot restore detail lost to pure-white clipping.")

    # 3. CLAHE if contrast is still low (checked after gamma)
    if "clahe" in enabled and quality.contrast_status in act:
        mid = assess_image_quality(working, color_order=order) if result.steps else quality
        if mid.ok and mid.contrast_status in act:
            working = apply_clahe(working, p["clahe_clip_limit"], p["clahe_tile_grid"], order)
            record("clahe", f"Contrast is {mid.contrast_status} (std {mid.contrast:.1f}).",
                   clip_limit=p["clahe_clip_limit"], tile_grid=p["clahe_tile_grid"])
        elif result.steps:
            result.notes.append("Contrast was low but improved after earlier steps, so CLAHE was skipped.")

    # 4. Mild sharpening
    if "sharpen" in enabled and detail_ok and quality.blur_status in act:
        working = apply_sharpen(working, p["sharpen_amount"], p["sharpen_sigma"], order)
        record("sharpen", f"Blur level is {quality.blur_status} (Laplacian variance {quality.blur_score:.1f}).",
               amount=p["sharpen_amount"], sigma=p["sharpen_sigma"])
        if quality.blur_status == POOR:
            result.notes.append("Mild sharpening cannot undo heavy blur.")

    if not result.steps:
        result.notes.append("No enhancement recommended for this crop.")
        result.enhanced = original.copy()
        return result

    result.enhanced = _restore(working, single)
    if reassess:
        result.quality_after = assess_image_quality(result.enhanced, color_order=order)
        result.notes.append("quality_after is measured on the enhanced image; it does not prove better recognition.")
    return result


# ------------------------------------------------------------- integration
def enhance_faces_in_image(
    image: ImageInput,
    detector=None,
    min_confidence: Optional[float] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[List[FaceEnhancement], Optional[str]]:
    """Detect faces (Step 2), crop them, and enhance each crop adaptively.

    Each FaceEnhancement holds the original crop, the enhanced crop and the
    record of what was done, so Step 6 can use either version. Nothing is
    written to disk and enrollment data is not touched.

    Returns:
        (list of FaceEnhancement, error message or None). No face is not an error.
    """
    detection = detect_faces(image, detector=detector, min_confidence=min_confidence)
    if not detection.ok:
        return [], detection.error
    if detection.num_faces == 0:
        return [], None
    try:
        pil = load_image(image)
    except (FileNotFoundError, ValueError) as exc:
        return [], str(exc)

    items: List[FaceEnhancement] = []
    for face in detection.faces:
        crop = crop_face_region(pil, face)
        if crop is None:
            res = EnhancementResult(error=f"Face box {face.box} lies outside the image.")
        else:
            res = enhance_adaptive(crop, color_order="RGB", params=params)
        items.append(FaceEnhancement(face=face, result=res))
    return items, None


# --------------------------------------------------------------------- CLI
def _describe(res: EnhancementResult, indent: str = "  ") -> None:
    if not res.ok:
        print(f"{indent}Error: {res.error}")
        return
    q = res.quality_before
    print(f"{indent}Before: category {q.category}, blur {q.blur_score}, brightness {q.brightness}, "
          f"contrast {q.contrast}, size {q.width}x{q.height}")
    if res.estimated_noise_sigma is not None:
        print(f"{indent}Estimated noise sigma: {res.estimated_noise_sigma:.2f}")
    if res.was_enhanced:
        for s in res.steps:
            print(f"{indent}Applied {s.name} {s.params}: {s.reason}")
        qa = res.quality_after
        if qa is not None and qa.ok:
            print(f"{indent}After:  category {qa.category}, blur {qa.blur_score:.1f}, "
                  f"brightness {qa.brightness:.1f}, contrast {qa.contrast:.1f}")
    for n in res.notes:
        print(f"{indent}Note: {n}")
    print(f"{indent}{res.limitation}")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Adaptive enhancement of face crops (local, CPU).")
    parser.add_argument("image_path")
    parser.add_argument("--whole-image", action="store_true", help="Treat the whole image as one crop")
    parser.add_argument("--output-dir", help="Optional folder to save original/enhanced crops as PNG")
    args = parser.parse_args()

    out_dir = Path(args.output_dir) if args.output_dir else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    def save(res: EnhancementResult, stem: str) -> None:
        if out_dir is None or not res.ok:
            return
        Image.fromarray(res.original).save(out_dir / f"{stem}_original.png")
        Image.fromarray(res.enhanced).save(out_dir / f"{stem}_enhanced.png")
        print(f"  Saved {stem}_original.png and {stem}_enhanced.png in {out_dir}")

    if args.whole_image:
        try:
            res = enhance_adaptive(np.asarray(load_image(args.image_path)), color_order="RGB")
        except (FileNotFoundError, ValueError) as exc:
            res = EnhancementResult(error=str(exc))
        _describe(res)
        save(res, "image")
    else:
        faces, err = enhance_faces_in_image(args.image_path)
        if err:
            print(f"Error: {err}")
        elif not faces:
            print("No face detected.")
        for n, fe in enumerate(faces, 1):
            print(f"Face {n}: detection confidence {fe.face.confidence:.3f}")
            _describe(fe.result)
            save(fe.result, f"face{n}")
