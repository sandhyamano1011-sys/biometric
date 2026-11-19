"""Tests for modules/image_quality.py.

Test kinds:
  [SYNTHETIC]  Images generated in code (noise, blur, flat colors). They check
               that the measurements move in the right direction and that the
               code handles bad input. They do NOT show how well the metrics
               work on real faces.
  [MOCKED]     Synthetic image plus a fake detector, for the MTCNN integration helper.
  [REAL FACE]  Need a real face photo. Skipped unless one is found in data/test/
               (.jpg/.jpeg/.png) or FACE_TEST_IMAGE is set.
"""
import os
from dataclasses import fields
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

import config
from modules.image_quality import (
    GOOD,
    MODERATE,
    POOR,
    QualityResult,
    assess_faces_in_image,
    assess_image_quality,
    measure_blur,
)

RNG = np.random.default_rng(0)


# ------------------------------------------------------ synthetic images
def noise_image(size=112, mean=128, std=60, seed=0):
    """Random-texture RGB image: lots of edges, controllable brightness/contrast."""
    rng = np.random.default_rng(seed)
    arr = rng.normal(mean, std, (size, size, 3))
    return np.clip(arr, 0, 255).astype(np.uint8)


def sharp():
    return noise_image()


def blurred():
    return cv2.GaussianBlur(noise_image(), (0, 0), sigmaX=6)


class FakeDetector:
    def __init__(self, boxes=None, probs=None):
        self.boxes, self.probs = boxes, probs

    def detect(self, img, landmarks=False):
        return self.boxes, self.probs, None


def find_real_face_image():
    env = os.environ.get("FACE_TEST_IMAGE")
    if env and Path(env).is_file():
        return Path(env)
    for pattern in ("*.jpg", "*.jpeg", "*.png"):
        found = sorted(config.TEST_DIR.glob(pattern))
        if found:
            return found[0]
    return None


# ========================================================= [SYNTHETIC] metrics
def test_sharp_image_is_good_overall():
    r = assess_image_quality(sharp())
    assert r.ok and r.category == GOOD
    assert (r.blur_status, r.brightness_status, r.contrast_status, r.resolution_status) == (
        GOOD, "OK", GOOD, "OK",
    )
    assert r.warnings == []


def test_blurred_image_scores_lower_and_is_flagged():
    s, b = assess_image_quality(sharp()), assess_image_quality(blurred())
    assert b.blur_score < s.blur_score
    assert b.blur_status == POOR and b.category == POOR
    assert any("blur" in w.lower() for w in b.warnings)


def test_dark_image_is_underexposed():
    r = assess_image_quality(noise_image(mean=15, std=8))
    assert r.brightness < 40 and r.brightness_status == "UNDEREXPOSED" and r.brightness_level == POOR
    assert r.category == POOR and any("underexposed" in w for w in r.warnings)


def test_overexposed_image_is_flagged():
    r = assess_image_quality(noise_image(mean=245, std=8))
    assert r.brightness > 220 and r.brightness_status == "OVEREXPOSED" and r.brightness_level == POOR
    assert any("overexposed" in w for w in r.warnings)


def test_moderately_dark_is_moderate_not_poor():
    r = assess_image_quality(noise_image(mean=55, std=40))
    assert r.brightness_status == "UNDEREXPOSED" and r.brightness_level == MODERATE


def test_low_contrast_image_is_flagged():
    r = assess_image_quality(noise_image(mean=128, std=4))
    assert r.contrast < 15 and r.contrast_status == POOR
    assert any("contrast" in w.lower() for w in r.warnings)


def test_small_crop_is_flagged_but_still_measured():
    r = assess_image_quality(noise_image(size=24))
    assert (r.width, r.height, r.pixel_count) == (24, 24, 576)
    assert r.resolution_status == "TOO_SMALL" and r.category == POOR
    assert r.blur_score is not None and any("small" in w.lower() for w in r.warnings)


def test_borderline_size_is_small_not_too_small():
    r = assess_image_quality(noise_image(size=60))
    assert r.resolution_status == "SMALL" and r.category in (MODERATE, POOR)


def test_non_square_uses_shortest_side():
    arr = np.clip(np.random.default_rng(1).normal(128, 40, (200, 30, 3)), 0, 255).astype(np.uint8)
    r = assess_image_quality(arr)
    assert (r.width, r.height) == (30, 200) and r.resolution_status == "TOO_SMALL"


def test_tiny_crops_do_not_crash():
    for shape in [(1, 1, 3), (2, 50, 3), (1, 1)]:
        r = assess_image_quality(np.full(shape, 100, np.uint8))
        assert r.ok and r.resolution_status == "TOO_SMALL" and r.category == POOR
        assert r.blur_score is None and r.warnings


def test_blur_reference_size_makes_scores_size_comparable():
    big = cv2.resize(noise_image(), (224, 224), interpolation=cv2.INTER_AREA)
    small = noise_image()
    a = measure_blur(cv2.cvtColor(big, cv2.COLOR_RGB2GRAY), 112)
    b = measure_blur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), 112)
    assert a == pytest.approx(b, rel=0.35)


def test_thresholds_are_configurable():
    img = sharp()
    assert assess_image_quality(img).category == GOOD
    strict = assess_image_quality(img, thresholds={"min_side_moderate_below_px": 500})
    assert strict.resolution_status == "SMALL" and strict.category == MODERATE


def test_measurements_match_numpy_definitions():
    gray = np.tile(np.arange(0, 200, dtype=np.uint8), (100, 1))
    r = assess_image_quality(gray, thresholds={"blur_reference_size": None})
    assert r.brightness == pytest.approx(float(gray.mean()))
    assert r.contrast == pytest.approx(float(gray.std()))
    assert r.blur_score == pytest.approx(float(cv2.Laplacian(gray, cv2.CV_64F).var()))


# ========================================================== [SYNTHETIC] errors
@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((0, 0, 3), np.uint8),
        np.array([], dtype=np.uint8),
        None,
        42,
        [[1, 2], [3, 4]],
        np.zeros((10, 10, 4), np.uint8),   # RGBA is ambiguous: rejected
        np.zeros((10, 10, 2), np.uint8),
        np.zeros((4, 4, 3, 3), np.uint8),
        np.zeros((10, 10, 3), np.float32),  # float range is ambiguous: rejected
        np.zeros((10, 10), np.uint16),
    ],
)
def test_invalid_input_returns_error_not_exception(bad):
    r = assess_image_quality(bad)
    assert isinstance(r, QualityResult)
    assert not r.ok and r.category is None and r.error and r.blur_score is None


def test_bad_color_order_returns_error():
    r = assess_image_quality(sharp(), color_order="HSV")
    assert not r.ok and "color_order" in r.error


def test_missing_and_corrupt_files_return_errors(tmp_path):
    assert "not found" in assess_image_quality(tmp_path / "nope.png").error
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    assert "Cannot read" in assess_image_quality(bad).error


def test_file_path_and_pil_inputs_work(tmp_path):
    p = tmp_path / "ok.png"
    Image.fromarray(sharp()).save(p)
    from_path = assess_image_quality(p)
    from_pil = assess_image_quality(Image.fromarray(sharp()))
    assert from_path.ok and from_pil.ok
    assert from_path.blur_score == pytest.approx(from_pil.blur_score)


def test_all_returned_numbers_are_finite():
    r = assess_image_quality(sharp())
    for v in (r.blur_score, r.brightness, r.contrast):
        assert np.isfinite(v)


def test_non_finite_measurement_becomes_error(monkeypatch):
    import modules.image_quality as iq

    monkeypatch.setattr(iq, "measure_contrast", lambda g: float("nan"))
    r = assess_image_quality(sharp())
    assert not r.ok and "NaN" in r.error and r.category is None


# ============================================== [SYNTHETIC] grayscale, RGB, BGR
def test_grayscale_2d_and_single_channel_agree():
    gray = cv2.cvtColor(sharp(), cv2.COLOR_RGB2GRAY)
    a = assess_image_quality(gray)
    b = assess_image_quality(gray[:, :, None])
    assert a.ok and b.ok and a.brightness == pytest.approx(b.brightness)
    assert a.blur_score == pytest.approx(b.blur_score)


def test_gray_input_ignores_color_order():
    gray = cv2.cvtColor(sharp(), cv2.COLOR_RGB2GRAY)
    assert assess_image_quality(gray, "RGB").brightness == assess_image_quality(gray, "BGR").brightness


def test_color_order_is_respected():
    red_rgb = np.zeros((100, 100, 3), np.uint8)
    red_rgb[..., 0] = 255                   # pure red when read as RGB
    as_rgb = assess_image_quality(red_rgb, "RGB").brightness   # red luma ~ 76
    as_bgr = assess_image_quality(red_rgb, "BGR").brightness   # same bytes read as blue ~ 29
    assert as_rgb == pytest.approx(76, abs=2)
    assert as_bgr == pytest.approx(29, abs=2)


def test_rgb_and_bgr_of_same_picture_give_same_result():
    rgb = sharp()
    bgr = rgb[:, :, ::-1].copy()
    a, b = assess_image_quality(rgb, "RGB"), assess_image_quality(bgr, "BGR")
    assert a.brightness == pytest.approx(b.brightness, abs=1e-6)
    assert a.blur_score == pytest.approx(b.blur_score, rel=1e-6)


# ============================================== [SYNTHETIC] output structure
EXPECTED_FIELDS = {
    "blur_score", "brightness", "contrast", "width", "height", "pixel_count",
    "blur_status", "brightness_status", "brightness_level", "contrast_status",
    "resolution_status", "category", "warnings", "error", "validated",
}


@pytest.mark.parametrize("img", [sharp(), np.zeros((0, 0), np.uint8), np.full((2, 2), 9, np.uint8)])
def test_output_structure_is_stable(img):
    r = assess_image_quality(img)
    assert {f.name for f in fields(r)} == EXPECTED_FIELDS
    assert set(r.to_dict()) == EXPECTED_FIELDS
    assert isinstance(r.warnings, list)
    assert r.validated is False


def test_result_has_no_hidden_single_score():
    r = assess_image_quality(sharp())
    assert not hasattr(r, "score") and not hasattr(r, "quality_score")


# =========================================================== [MOCKED] helper
def test_helper_assesses_each_detected_face_without_rejecting():
    img = noise_image(size=200)
    det = FakeDetector(
        np.array([[0.0, 0.0, 100.0, 100.0], [120.0, 120.0, 140.0, 140.0]]),
        np.array([0.99, 0.95]),
    )
    report = assess_faces_in_image(img, detector=det)
    assert report.ok and len(report.faces) == 2
    big, tiny = report.faces[0].quality, report.faces[1].quality
    assert (big.width, big.height) == (100, 100) and big.resolution_status == "OK"
    assert (tiny.width, tiny.height) == (20, 20) and tiny.category == POOR
    assert not hasattr(report.faces[1], "rejected")  # poor quality is reported, never a rejection


def test_helper_crop_is_not_resized():
    img = noise_image(size=300)
    det = FakeDetector(np.array([[10.0, 10.0, 70.0, 130.0]]), np.array([0.99]))
    q = assess_faces_in_image(img, detector=det).faces[0].quality
    assert (q.width, q.height) == (60, 120)


def test_helper_no_face_and_bad_inputs(tmp_path):
    img = noise_image()
    none = assess_faces_in_image(img, detector=FakeDetector(None, [None]))
    assert none.ok and none.faces == []
    assert not assess_faces_in_image(tmp_path / "nope.jpg", detector=FakeDetector()).ok
    assert not assess_faces_in_image(np.zeros((0, 0, 3), np.uint8), detector=FakeDetector()).ok


def test_helper_box_outside_image_gives_error_for_that_face_only():
    img = noise_image(size=100)
    det = FakeDetector(
        np.array([[500.0, 500.0, 600.0, 600.0], [0.0, 0.0, 90.0, 90.0]]), np.array([0.99, 0.99])
    )
    faces = assess_faces_in_image(img, detector=det).faces
    assert not faces[0].quality.ok and faces[1].quality.ok


# ============================================================== [REAL FACE]
def test_real_face_quality_values_are_finite():
    path = find_real_face_image()
    if path is None:
        pytest.skip("No real face image. Put one in data/test/ or set FACE_TEST_IMAGE.")
    from modules.face_detection import create_detector

    report = assess_faces_in_image(path, detector=create_detector(device="cpu"))
    assert report.ok and len(report.faces) >= 1
    q = report.faces[0].quality
    assert q.ok and q.category in (GOOD, MODERATE, POOR)
    assert all(np.isfinite(v) for v in (q.blur_score, q.brightness, q.contrast))
