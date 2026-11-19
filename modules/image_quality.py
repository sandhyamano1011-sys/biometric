"""Image quality assessment (IQA) for face crops, using OpenCV and NumPy.

This module MEASURES quality. It never rejects a person and makes no
recognition decision. It is independent of face recognition: it only imports
the Step 2 detector helpers, and it does not touch FaceNet or embeddings.

Measurements (each reported separately, nothing is hidden in one score):
    blur        Variance of the Laplacian of the gray image.
    brightness  Mean gray level, 0 (black) to 255 (white).
    contrast    Standard deviation of the gray levels.
    resolution  Crop width, height and pixel count.

Classification:
    Each measurement gets its own status. The overall category is the WORST of
    them (GOOD < MODERATE < POOR). The cut-offs live in config.QUALITY. They are
    hand-picked heuristic starting points. They are NOT scientifically validated
    and were NOT tuned on any dataset. Treat the category as a rough label, and
    re-tune the thresholds on your own data before relying on it.

Input conventions:
    - NumPy arrays must be uint8: (H, W) gray, (H, W, 1) gray, or (H, W, 3) color.
    - For 3-channel arrays you state the channel order with color_order="RGB"
      (default, matches Steps 2 and 3) or "BGR" (what cv2.imread returns).
    - PIL images and file paths are always handled as RGB.
    - Bad input never raises: the result has `error` set and `category` None.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

import config
from modules.face_detection import Face, ImageInput, detect_faces, load_image

logger = logging.getLogger(__name__)

# Category and status labels
GOOD, MODERATE, POOR = "GOOD", "MODERATE", "POOR"
_SEVERITY = {GOOD: 0, MODERATE: 1, POOR: 2}


# ------------------------------------------------------------ result types
@dataclass
class QualityResult:
    """Quality measurements for one image or face crop.

    Attributes:
        blur_score: Laplacian variance (higher = sharper). None if not measured.
        brightness: Mean gray level 0-255. None if not measured.
        contrast: Gray-level standard deviation. None if not measured.
        width, height, pixel_count: Size of the crop that was assessed.
        blur_status: GOOD / MODERATE / POOR / UNKNOWN.
        brightness_status: OK / UNDEREXPOSED / OVEREXPOSED / UNKNOWN, with a
            severity flag in `brightness_level`.
        brightness_level, contrast_status: GOOD / MODERATE / POOR / UNKNOWN.
        resolution_status: OK / SMALL / TOO_SMALL / UNKNOWN.
        category: Overall GOOD / MODERATE / POOR (worst of the four checks), or
            None if the input could not be assessed (see `error`).
        warnings: Human-readable notes about each problem found.
        error: None on success, otherwise why the input could not be assessed.
        validated: Always False. The thresholds are heuristics, not validated.
    """

    blur_score: Optional[float] = None
    brightness: Optional[float] = None
    contrast: Optional[float] = None
    width: int = 0
    height: int = 0
    pixel_count: int = 0
    blur_status: str = "UNKNOWN"
    brightness_status: str = "UNKNOWN"
    brightness_level: str = "UNKNOWN"
    contrast_status: str = "UNKNOWN"
    resolution_status: str = "UNKNOWN"
    category: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None
    validated: bool = False

    @property
    def ok(self) -> bool:
        """True if the image could be assessed."""
        return self.error is None

    def to_dict(self) -> dict:
        """Plain dictionary of all fields (handy for logging or saving)."""
        return asdict(self)


@dataclass
class FaceQuality:
    """Quality of one face found by the Step 2 detector."""

    face: Face
    quality: QualityResult


@dataclass
class ImageQualityReport:
    """Quality of every face detected in one image.

    `error` is set only if the image or detection failed. An image with no
    faces is not an error: `faces` is simply empty.
    """

    faces: List[FaceQuality] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


# --------------------------------------------------------------- internals
def _error(message: str, width: int = 0, height: int = 0) -> QualityResult:
    logger.warning("Quality assessment failed: %s", message)
    return QualityResult(width=width, height=height, pixel_count=width * height, error=message)


def _to_gray(image: ImageInput, color_order: str) -> np.ndarray:
    """Convert any accepted input to a 2-D uint8 gray array.

    Raises:
        ValueError: with a clear message for any unsupported input.
    """
    if isinstance(image, (str, Path)):
        # Step 2 loader: validates the path, decodes fully, returns RGB PIL.
        # It raises FileNotFoundError (not a ValueError) for a missing file.
        try:
            image = load_image(image)
        except FileNotFoundError as exc:
            raise ValueError(str(exc)) from exc
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"))
        color_order = "RGB"

    if not isinstance(image, np.ndarray):
        raise ValueError(f"Unsupported image type: {type(image).__name__}")
    if image.size == 0:
        raise ValueError("Image is empty.")
    if image.dtype != np.uint8:
        raise ValueError(
            f"Image dtype must be uint8 (0-255), got {image.dtype}. Convert it first, "
            "because float images could be scaled 0-1 or 0-255."
        )

    if image.ndim == 2:
        return np.ascontiguousarray(image)
    if image.ndim == 3 and image.shape[2] == 1:
        return np.ascontiguousarray(image[:, :, 0])
    if image.ndim == 3 and image.shape[2] == 3:
        order = str(color_order).upper()
        if order == "RGB":
            code = cv2.COLOR_RGB2GRAY
        elif order == "BGR":
            code = cv2.COLOR_BGR2GRAY
        else:
            raise ValueError(f"color_order must be 'RGB' or 'BGR', got {color_order!r}.")
        return cv2.cvtColor(np.ascontiguousarray(image), code)
    raise ValueError(f"Unsupported image shape {image.shape}; expected (H,W), (H,W,1) or (H,W,3).")


def _merged_thresholds(overrides: Optional[Dict[str, float]]) -> Dict[str, float]:
    t = dict(config.QUALITY)
    if overrides:
        t.update(overrides)
    return t


def _worse(a: str, b: str) -> str:
    return a if _SEVERITY[a] >= _SEVERITY[b] else b


# --------------------------------------------------------- the measurements
def measure_blur(gray: np.ndarray, reference_size: Optional[int] = None) -> float:
    """Blur indicator: variance of the Laplacian.

    The Laplacian highlights fast intensity changes (edges). A sharp image has
    strong edges, so the variance is high. A blurry image has weak edges, so the
    variance is low.

    This is a blur INDICATOR, not a universal quality measure. It also depends
    on image content (a smooth face with little texture scores low even when in
    focus), on noise (noise raises the score), and on image size. To keep scores
    comparable between crops of different sizes, the crop is first resized to
    `reference_size` x `reference_size` (set to None to measure at original size).
    """
    if reference_size:
        interp = cv2.INTER_AREA if max(gray.shape) > reference_size else cv2.INTER_LINEAR
        gray = cv2.resize(gray, (reference_size, reference_size), interpolation=interp)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def measure_brightness(gray: np.ndarray) -> float:
    """Mean gray level from 0 (black) to 255 (white)."""
    return float(np.mean(gray))


def measure_contrast(gray: np.ndarray) -> float:
    """Contrast as the standard deviation of gray levels.

    A flat, washed-out or uniformly dark image has a low value. A scene with a
    wide spread from dark to bright has a high value.
    """
    return float(np.std(gray))


def _classify_blur(score: float, t: Dict[str, float]) -> str:
    if score < t["blur_poor_below"]:
        return POOR
    return MODERATE if score < t["blur_moderate_below"] else GOOD


def _classify_brightness(value: float, t: Dict[str, float]) -> Tuple[str, str]:
    """Return (status, level) for the mean gray level."""
    if value < t["brightness_poor_below"]:
        return "UNDEREXPOSED", POOR
    if value < t["brightness_moderate_below"]:
        return "UNDEREXPOSED", MODERATE
    if value > t["brightness_poor_above"]:
        return "OVEREXPOSED", POOR
    if value > t["brightness_moderate_above"]:
        return "OVEREXPOSED", MODERATE
    return "OK", GOOD


def _classify_contrast(value: float, t: Dict[str, float]) -> str:
    if value < t["contrast_poor_below"]:
        return POOR
    return MODERATE if value < t["contrast_moderate_below"] else GOOD


def _classify_resolution(width: int, height: int, t: Dict[str, float]) -> Tuple[str, str]:
    """Return (status, level) from the SHORTEST side of the crop."""
    side = min(width, height)
    if side < t["min_side_poor_below_px"]:
        return "TOO_SMALL", POOR
    if side < t["min_side_moderate_below_px"]:
        return "SMALL", MODERATE
    return "OK", GOOD


# ------------------------------------------------------------- main function
def assess_image_quality(
    image: ImageInput,
    color_order: str = "RGB",
    thresholds: Optional[Dict[str, float]] = None,
) -> QualityResult:
    """Measure the quality of one face crop (or any image). Never raises.

    Args:
        image: uint8 NumPy array (gray or 3-channel), PIL image, or file path.
        color_order: "RGB" or "BGR" for 3-channel NumPy arrays. Ignored for
            gray arrays, PIL images and file paths.
        thresholds: Optional overrides for entries of config.QUALITY.

    Returns:
        QualityResult. Check `result.ok` first. On error, `category` is None.
    """
    try:
        gray = _to_gray(image, color_order)
    except ValueError as exc:
        return _error(str(exc))
    except Exception as exc:  # anything unexpected from OpenCV / PIL
        return _error(f"Unexpected problem reading the image: {exc}")

    height, width = gray.shape
    t = _merged_thresholds(thresholds)
    result = QualityResult(width=width, height=height, pixel_count=width * height)

    # Resolution first: it is meaningful even for crops too tiny to measure.
    result.resolution_status, res_level = _classify_resolution(width, height, t)
    if result.resolution_status != "OK":
        result.warnings.append(
            f"Small face crop: {width}x{height} px (shortest side below "
            f"{t['min_side_poor_below_px'] if res_level == POOR else t['min_side_moderate_below_px']} px)."
        )

    if min(width, height) < 3:
        # The Laplacian needs a 3x3 neighbourhood.
        result.warnings.append("Crop is too small to measure blur, brightness and contrast.")
        result.category = POOR
        return result

    try:
        blur = measure_blur(gray, t.get("blur_reference_size"))
        brightness = measure_brightness(gray)
        contrast = measure_contrast(gray)
    except Exception as exc:
        return _error(f"Measurement failed: {exc}", width, height)

    if not all(np.isfinite(v) for v in (blur, brightness, contrast)):
        return _error("A measurement was NaN or infinite.", width, height)

    result.blur_score, result.brightness, result.contrast = blur, brightness, contrast

    result.blur_status = _classify_blur(blur, t)
    result.brightness_status, result.brightness_level = _classify_brightness(brightness, t)
    result.contrast_status = _classify_contrast(contrast, t)

    if result.blur_status != GOOD:
        result.warnings.append(f"Possible blur: Laplacian variance {blur:.1f} ({result.blur_status}).")
    if result.brightness_level != GOOD:
        result.warnings.append(
            f"Possible {result.brightness_status.lower()} image: mean brightness {brightness:.1f} ({result.brightness_level})."
        )
    if result.contrast_status != GOOD:
        result.warnings.append(f"Low contrast: standard deviation {contrast:.1f} ({result.contrast_status}).")

    category = res_level
    for level in (result.blur_status, result.brightness_level, result.contrast_status):
        category = _worse(category, level)
    result.category = category
    return result


# ------------------------------------------------------------- integration
def crop_face_region(image: Image.Image, face: Face) -> Optional[np.ndarray]:
    """Cut a detected face out of a PIL image as a raw uint8 RGB array.

    Unlike the FaceNet preparation step in face_recognition.py, this does NOT
    resize or rescale pixels, so resolution and brightness stay true to the
    original photo. Returns None if the box lies outside the image.
    """
    x1, y1, x2, y2 = face.box
    left, top = max(0, int(round(x1))), max(0, int(round(y1)))
    right, bottom = min(image.width, int(round(x2))), min(image.height, int(round(y2)))
    if right <= left or bottom <= top:
        return None
    return np.asarray(image.convert("RGB").crop((left, top, right, bottom)))


def assess_faces_in_image(
    image: ImageInput,
    detector=None,
    min_confidence: Optional[float] = None,
    thresholds: Optional[Dict[str, float]] = None,
) -> ImageQualityReport:
    """Detect faces with the Step 2 MTCNN module and assess each face crop.

    This only reports quality. It does not reject or accept anyone.

    Args:
        image: File path, RGB NumPy array, or PIL image (as in Step 2).
        detector: Optional MTCNN detector from modules.face_detection.
        min_confidence: Optional detection confidence cut-off.
        thresholds: Optional overrides for config.QUALITY.
    """
    detection = detect_faces(image, detector=detector, min_confidence=min_confidence)
    if not detection.ok:
        return ImageQualityReport(error=detection.error)
    if detection.num_faces == 0:
        return ImageQualityReport()

    try:
        pil = load_image(image)
    except (FileNotFoundError, ValueError) as exc:
        return ImageQualityReport(error=str(exc))

    items: List[FaceQuality] = []
    for face in detection.faces:
        crop = crop_face_region(pil, face)
        if crop is None:
            quality = _error(f"Face box {face.box} lies outside the image.")
        else:
            quality = assess_image_quality(crop, color_order="RGB", thresholds=thresholds)
        items.append(FaceQuality(face=face, quality=quality))
    return ImageQualityReport(faces=items)


# --------------------------------------------------------------------- CLI
def _print_quality(q: QualityResult, indent: str = "  ") -> None:
    if not q.ok:
        print(f"{indent}Error: {q.error}")
        return
    print(f"{indent}Size: {q.width}x{q.height} px ({q.pixel_count} px)  resolution: {q.resolution_status}")
    if q.blur_score is not None:
        print(f"{indent}Blur (Laplacian variance): {q.blur_score:.1f}  -> {q.blur_status}")
        print(f"{indent}Brightness (mean gray):    {q.brightness:.1f}  -> {q.brightness_status} ({q.brightness_level})")
        print(f"{indent}Contrast (gray std):       {q.contrast:.1f}  -> {q.contrast_status}")
    print(f"{indent}Category: {q.category}  (heuristic thresholds, not validated)")
    for w in q.warnings:
        print(f"{indent}Warning: {w}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Assess image quality of faces (local, CPU).")
    parser.add_argument("image_path", help="Path to an image file")
    parser.add_argument(
        "--whole-image",
        action="store_true",
        help="Assess the whole image as one crop instead of detecting faces first",
    )
    args = parser.parse_args()

    if args.whole_image:
        _print_quality(assess_image_quality(args.image_path), indent="")
    else:
        report = assess_faces_in_image(args.image_path)
        if not report.ok:
            print(f"Error: {report.error}")
        elif not report.faces:
            print("No face detected.")
        for n, fq in enumerate(report.faces, 1):
            print(f"Face {n}: detection confidence {fq.face.confidence:.3f}")
            _print_quality(fq.quality)
