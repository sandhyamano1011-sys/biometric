"""Face detection using MTCNN (facenet-pytorch).

This module only FINDS faces. It does not create embeddings or identify anyone.

Note: the first time an MTCNN detector is created, facenet-pytorch loads its
small detection weights (P-Net, R-Net, O-Net). They are bundled inside the
facenet-pytorch pip package, so no separate download happens at runtime.
All processing is local.

Typical use:
    from modules.face_detection import detect_faces
    result = detect_faces("data/test/person.jpg")
    if result.ok:
        for face in result.faces:
            print(face.box, face.confidence)
    else:
        print("Problem:", result.error)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
from PIL import Image

import config

logger = logging.getLogger(__name__)

# Accepted image inputs: a file path, a NumPy array (H x W x 3, RGB), or a PIL image.
ImageInput = Union[str, Path, np.ndarray, Image.Image]


@dataclass
class Face:
    """One detected face.

    Attributes:
        box: (x1, y1, x2, y2) pixel coordinates (left, top, right, bottom).
        confidence: Detection probability between 0 and 1.
        landmarks: Five (x, y) points in this order: left eye, right eye,
            nose, left mouth corner, right mouth corner. None if unavailable.
    """

    box: Tuple[float, float, float, float]
    confidence: float
    landmarks: Optional[List[Tuple[float, float]]] = None


@dataclass
class DetectionResult:
    """Outcome of running face detection on one image.

    Attributes:
        faces: Detected faces (empty list if none were found or on error).
        image_size: (width, height) of the image, or None if it could not be loaded.
        error: None on success. Otherwise a short message explaining the failure.
            "No face found" is NOT an error: ok is True and faces is empty.
    """

    faces: List[Face] = field(default_factory=list)
    image_size: Optional[Tuple[int, int]] = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        """True if the image was processed without error."""
        return self.error is None

    @property
    def num_faces(self) -> int:
        """Number of detected faces."""
        return len(self.faces)


def create_detector(
    device: Optional[str] = None,
    min_face_size: Optional[int] = None,
    thresholds: Optional[Tuple[float, float, float]] = None,
):
    """Create an MTCNN detector that returns ALL faces in an image.

    Args:
        device: "cpu" (default from config.py) or "cuda".
        min_face_size: Smallest face (in pixels) to look for.
        thresholds: Confidence thresholds for the three MTCNN stages.

    Returns:
        A facenet_pytorch.MTCNN instance.
    """
    # Imported here so that importing this module works even before torch is installed.
    from facenet_pytorch import MTCNN

    settings = config.DETECTION
    return MTCNN(
        keep_all=True,
        device=device or config.RESOURCE["device"],
        min_face_size=min_face_size or settings["min_face_size"],
        thresholds=list(thresholds or settings["thresholds"]),
        post_process=False,
    )


_default_detector = None


def _get_default_detector():
    """Create the shared detector on first use, then reuse it."""
    global _default_detector
    if _default_detector is None:
        _default_detector = create_detector()
    return _default_detector


def load_image(image: ImageInput) -> Image.Image:
    """Convert a path, NumPy array, or PIL image into an RGB PIL image.

    Raises:
        FileNotFoundError: The path does not exist.
        ValueError: The image is empty, corrupted, or has an unsupported type/shape.
    """
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        try:
            with Image.open(path) as img:
                img.load()  # force full decode so corrupt files fail here
                pil = img.convert("RGB")
        except Exception as exc:  # PIL raises several different error types
            raise ValueError(f"Cannot read image '{path}': {exc}") from exc
    elif isinstance(image, Image.Image):
        try:
            pil = image.convert("RGB")
        except Exception as exc:
            raise ValueError(f"Cannot read PIL image: {exc}") from exc
    elif isinstance(image, np.ndarray):
        if image.size == 0:
            raise ValueError("Image array is empty.")
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected an H x W x 3 array, got shape {image.shape}.")
        pil = Image.fromarray(image.astype(np.uint8))
    else:
        raise ValueError(f"Unsupported image type: {type(image).__name__}")

    if pil.width == 0 or pil.height == 0:
        raise ValueError("Image has zero width or height.")
    return pil


def detect_faces(
    image: ImageInput,
    detector=None,
    min_confidence: Optional[float] = None,
) -> DetectionResult:
    """Detect all faces in an image. Never raises for bad input.

    Args:
        image: File path, RGB NumPy array, or PIL image.
        detector: Optional MTCNN detector (see create_detector). A shared
            default detector is created on first use if not given.
        min_confidence: Drop faces with confidence below this value.
            Defaults to config.DETECTION["min_confidence"].

    Returns:
        DetectionResult. Check result.ok first; then result.faces
        (empty list means no face was found).
    """
    try:
        pil = load_image(image)
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("Image rejected: %s", exc)
        return DetectionResult(error=str(exc))

    size = (pil.width, pil.height)
    threshold = (
        config.DETECTION["min_confidence"] if min_confidence is None else min_confidence
    )

    try:
        det = detector if detector is not None else _get_default_detector()
        boxes, probs, points = det.detect(pil, landmarks=True)
    except Exception as exc:  # e.g. torch missing, model load failure
        logger.error("Face detection failed: %s", exc)
        return DetectionResult(image_size=size, error=f"Detection failed: {exc}")

    # MTCNN returns None (or [None]) when no face is found.
    if boxes is None or probs is None:
        return DetectionResult(image_size=size)

    faces: List[Face] = []
    for i, (box, prob) in enumerate(zip(boxes, probs)):
        if prob is None or float(prob) < threshold:
            continue
        landmarks = None
        if points is not None:
            landmarks = [(float(x), float(y)) for x, y in points[i]]
        faces.append(
            Face(
                box=tuple(float(v) for v in box),
                confidence=float(prob),
                landmarks=landmarks,
            )
        )
    return DetectionResult(faces=faces, image_size=size)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Detect faces in an image (local, CPU).")
    parser.add_argument("image_path", help="Path to an image file")
    args = parser.parse_args()

    res = detect_faces(args.image_path)
    if not res.ok:
        print(f"Error: {res.error}")
    else:
        print(f"Image size: {res.image_size}  Faces found: {res.num_faces}")
        for n, f in enumerate(res.faces, 1):
            print(f"Face {n}: confidence={f.confidence:.3f}")
            print(f"  box={tuple(round(v, 1) for v in f.box)}")
            print(f"  landmarks={[(round(x, 1), round(y, 1)) for x, y in f.landmarks or []]}")
