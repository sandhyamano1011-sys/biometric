"""Tests for modules/face_detection.py.

Test kinds:
  [MOCKED]     Use a fake detector. Check our code's logic, not MTCNN accuracy.
  [REAL MODEL] Run the real MTCNN on synthetic images (no face needed).
  [REAL FACE]  Need a real face photo. Skipped unless one is found in data/test/
               (any .jpg/.jpeg/.png) or the FACE_TEST_IMAGE env var points to one.
"""
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import config
from modules.face_detection import DetectionResult, Face, detect_faces


# ---------------------------------------------------------------- helpers
class FakeDetector:
    """Mimics MTCNN.detect() with canned output."""

    def __init__(self, boxes=None, probs=None, points=None, raises=None):
        self.boxes, self.probs, self.points, self.raises = boxes, probs, points, raises

    def detect(self, img, landmarks=False):
        if self.raises:
            raise self.raises
        return self.boxes, self.probs, self.points


def _blank_image(tmp_path: Path, name="blank.png") -> Path:
    path = tmp_path / name
    Image.new("RGB", (200, 200), (128, 128, 128)).save(path)
    return path


def _find_real_face_image():
    env = os.environ.get("FACE_TEST_IMAGE")
    if env and Path(env).is_file():
        return Path(env)
    for pattern in ("*.jpg", "*.jpeg", "*.png"):
        found = sorted(config.TEST_DIR.glob(pattern))
        if found:
            return found[0]
    return None


def _two_face_points():
    pts = [(10, 10), (20, 10), (15, 15), (11, 20), (19, 20)]
    return np.array([pts, pts], dtype=float)


# ------------------------------------------------- [MOCKED] input handling
def test_invalid_path_returns_error(tmp_path):
    res = detect_faces(tmp_path / "does_not_exist.jpg", detector=FakeDetector())
    assert isinstance(res, DetectionResult)
    assert not res.ok and res.faces == [] and "not found" in res.error


def test_unreadable_image_returns_error(tmp_path):
    bad = tmp_path / "corrupt.jpg"
    bad.write_bytes(b"this is not an image")
    res = detect_faces(bad, detector=FakeDetector())
    assert not res.ok and res.faces == [] and "Cannot read" in res.error


def test_empty_file_returns_error(tmp_path):
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    assert not detect_faces(empty, detector=FakeDetector()).ok


def test_empty_array_returns_error():
    res = detect_faces(np.zeros((0, 0, 3), dtype=np.uint8), detector=FakeDetector())
    assert not res.ok and "empty" in res.error


def test_wrong_shape_and_type_return_error():
    assert not detect_faces(np.zeros((10, 10, 4), dtype=np.uint8), detector=FakeDetector()).ok
    assert not detect_faces(12345, detector=FakeDetector()).ok


# ------------------------------------------------ [MOCKED] detection logic
def test_no_face_is_not_an_error(tmp_path):
    res = detect_faces(_blank_image(tmp_path), detector=FakeDetector(None, [None], None))
    assert res.ok and res.num_faces == 0 and res.image_size == (200, 200)


def test_single_face_output_structure(tmp_path):
    det = FakeDetector(
        boxes=np.array([[10.0, 20.0, 110.0, 140.0]]),
        probs=np.array([0.99]),
        points=_two_face_points()[:1],
    )
    res = detect_faces(_blank_image(tmp_path), detector=det)
    assert res.ok and res.num_faces == 1
    face = res.faces[0]
    assert isinstance(face, Face)
    assert face.box == (10.0, 20.0, 110.0, 140.0)
    assert face.confidence == pytest.approx(0.99)
    assert len(face.landmarks) == 5 and all(len(p) == 2 for p in face.landmarks)


def test_multiple_faces_are_all_returned(tmp_path):
    det = FakeDetector(
        boxes=np.array([[0, 0, 50, 50], [100, 100, 160, 170]], dtype=float),
        probs=np.array([0.98, 0.95]),
        points=_two_face_points(),
    )
    res = detect_faces(_blank_image(tmp_path), detector=det)
    assert res.num_faces == 2
    assert [round(f.confidence, 2) for f in res.faces] == [0.98, 0.95]


def test_low_confidence_faces_are_filtered(tmp_path):
    det = FakeDetector(
        boxes=np.array([[0, 0, 50, 50], [100, 100, 160, 170]], dtype=float),
        probs=np.array([0.99, 0.50]),
        points=_two_face_points(),
    )
    res = detect_faces(_blank_image(tmp_path), detector=det, min_confidence=0.9)
    assert res.num_faces == 1 and res.faces[0].confidence == pytest.approx(0.99)


def test_missing_landmarks_gives_none(tmp_path):
    det = FakeDetector(np.array([[0, 0, 50, 50]], dtype=float), np.array([0.99]), None)
    res = detect_faces(_blank_image(tmp_path), detector=det)
    assert res.faces[0].landmarks is None


def test_detector_exception_is_caught(tmp_path):
    det = FakeDetector(raises=RuntimeError("boom"))
    res = detect_faces(_blank_image(tmp_path), detector=det)
    assert not res.ok and "boom" in res.error and res.image_size == (200, 200)


def test_accepts_numpy_and_pil_inputs():
    det = FakeDetector(None, [None], None)
    assert detect_faces(np.zeros((50, 60, 3), dtype=np.uint8), detector=det).image_size == (60, 50)
    assert detect_faces(Image.new("RGB", (30, 40)), detector=det).image_size == (30, 40)
    assert detect_faces(np.zeros((50, 60), dtype=np.uint8), detector=det).ok  # grayscale


# --------------------------------------------------------- [REAL MODEL]
@pytest.fixture(scope="module")
def real_detector():
    pytest.importorskip("facenet_pytorch")
    from modules.face_detection import create_detector

    return create_detector(device="cpu")


def test_real_model_blank_image_has_no_faces(real_detector, tmp_path):
    res = detect_faces(_blank_image(tmp_path), detector=real_detector)
    assert res.ok and res.num_faces == 0


def test_real_model_random_noise_does_not_crash(real_detector):
    noise = np.random.default_rng(0).integers(0, 255, (160, 160, 3), dtype=np.uint8)
    assert detect_faces(noise, detector=real_detector).ok


# ----------------------------------------------------------- [REAL FACE]
def test_real_face_image(real_detector):
    path = _find_real_face_image()
    if path is None:
        pytest.skip("No real face image. Put one in data/test/ or set FACE_TEST_IMAGE.")
    res = detect_faces(path, detector=real_detector)
    assert res.ok and res.num_faces >= 1
    face = res.faces[0]
    assert 0.0 <= face.confidence <= 1.0
    assert face.box[2] > face.box[0] and face.box[3] > face.box[1]
    assert len(face.landmarks) == 5
