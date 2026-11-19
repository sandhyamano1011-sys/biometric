"""Tests for modules/image_enhancement.py.

Test kinds:
  [SYNTHETIC]  Generated images (shapes, gradients, noise). They check that each
               method moves its target measurement in the expected direction, that
               the policy picks sensible methods, and that bad input is handled.
               They do NOT show that enhancement improves real-world face
               recognition. That needs real experiments.
  [MOCKED]     Synthetic image with a fake detector, for the MTCNN integration helper.
  [REAL FACE]  Need a real face photo. Skipped unless one is found in data/test/
               (.jpg/.jpeg/.png) or FACE_TEST_IMAGE is set.
"""
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

import config
from modules.image_enhancement import (
    EnhancementResult,
    apply_clahe,
    apply_denoise,
    apply_gamma,
    apply_sharpen,
    choose_gamma,
    enhance_adaptive,
    enhance_faces_in_image,
    estimate_noise_sigma,
)
from modules.image_quality import GOOD, assess_image_quality


# ------------------------------------------------------ synthetic images
def scene(seed=0, size=128, noise=0.0):
    """A clean, sharp, well-exposed RGB test picture made of shapes on a gradient."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size]
    img = (90 + 60 * x / size + 30 * np.sin(y / 9.0)).astype(np.float32)
    img = np.stack([img] * 3, -1)
    for _ in range(25):
        c = tuple(int(v) for v in rng.integers(20, 230, 3))
        if rng.random() < 0.5:
            cv2.circle(img, tuple(int(v) for v in rng.integers(0, size, 2)), int(rng.integers(5, 25)), c, -1)
        else:
            p = rng.integers(0, max(size - 30, 1), 2)
            cv2.rectangle(img, tuple(int(v) for v in p), tuple(int(v) for v in p + rng.integers(8, 30, 2)), c, -1)
    if noise:
        img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def gray_of(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def low_contrast(img):
    return (128 + (img.astype(np.float32) - 128) * 0.15).astype(np.uint8)


def dark(img):
    return (img.astype(np.float32) * 0.25).astype(np.uint8)


def bright(img):
    return (255 - (255 - img.astype(np.float32)) * 0.25).astype(np.uint8)


def blurred(img):
    return cv2.GaussianBlur(img, (0, 0), 3)


def lap_var(img):
    return float(cv2.Laplacian(gray_of(img), cv2.CV_64F).var())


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


# =================================================== [SYNTHETIC] the methods
def test_clahe_increases_contrast_of_low_contrast_image():
    img = low_contrast(scene())
    out = apply_clahe(img)
    assert gray_of(out).std() > gray_of(img).std() * 1.2
    # a higher clip limit allows a stronger stretch
    assert gray_of(apply_clahe(img, clip_limit=8.0)).std() > gray_of(out).std()


def test_clahe_keeps_colors_roughly_stable_by_working_on_lightness():
    img = low_contrast(scene())
    out = apply_clahe(img)
    lab_in, lab_out = cv2.cvtColor(img, cv2.COLOR_RGB2LAB), cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    # lightness changes a lot, the color channels change far less
    assert np.abs(lab_out[..., 0].astype(int) - lab_in[..., 0]).mean() > 3 * np.abs(
        lab_out[..., 1].astype(int) - lab_in[..., 1]
    ).mean()


def test_gamma_brightens_dark_and_darkens_bright():
    d, b = dark(scene()), bright(scene())
    assert apply_gamma(d, 2.0).mean() > d.mean() + 20
    assert apply_gamma(b, 0.5).mean() < b.mean() - 20


def test_gamma_one_is_identity_and_endpoints_fixed():
    img = scene()
    assert np.array_equal(apply_gamma(img, 1.0), img)
    ramp = np.array([[0, 255]], np.uint8)
    assert np.array_equal(apply_gamma(ramp, 2.2), ramp)


def test_denoise_reduces_noise():
    clean = scene()
    noisy = scene(noise=20, seed=0)  # same shapes, plus noise
    out = apply_denoise(noisy, strength=10)
    assert estimate_noise_sigma(out) < estimate_noise_sigma(noisy) * 0.6
    err_before = np.abs(noisy.astype(float) - clean).mean()
    err_after = np.abs(out.astype(float) - clean).mean()
    assert err_after < err_before


def test_denoise_default_strength_is_gentle_on_clean_image():
    img = scene()
    out = apply_denoise(img)  # default strength 3
    assert np.abs(out.astype(float) - img).mean() < 3.0


def test_denoise_bilateral_and_rgb_vs_bgr():
    noisy = scene(noise=20)
    assert estimate_noise_sigma(apply_denoise(noisy, 5, "bilateral")) < estimate_noise_sigma(noisy)
    bgr = noisy[:, :, ::-1].copy()
    out_rgb = apply_denoise(noisy, 5, color_order="RGB")
    out_bgr = apply_denoise(bgr, 5, color_order="BGR")
    assert np.abs(out_rgb.astype(int) - out_bgr[:, :, ::-1]).mean() < 1.0


def test_sharpen_increases_edge_strength_of_blurred_image():
    img = blurred(scene())
    out = apply_sharpen(img, amount=1.0)
    assert lap_var(out) > lap_var(img)


def test_sharpen_amount_zero_changes_nothing():
    img = blurred(scene())
    assert np.array_equal(apply_sharpen(img, amount=0.0), img)


def test_estimate_noise_tracks_added_noise():
    levels = [estimate_noise_sigma(scene(noise=n)) for n in (0, 5, 15)]
    assert levels[0] < 1 and levels[0] < levels[1] < levels[2]


def test_choose_gamma_direction_and_limits():
    assert choose_gamma(40, 120, 0.5, 2.5) > 1
    assert choose_gamma(230, 120, 0.5, 2.5) < 1
    assert choose_gamma(1, 120, 0.5, 2.5) == 2.5  # clamped
    assert choose_gamma(254, 120, 0.5, 2.5) == 0.5


# ============================================ [SYNTHETIC] shape/dtype/validity
@pytest.mark.parametrize(
    "fn",
    [
        lambda a: apply_clahe(a),
        lambda a: apply_gamma(a, 1.5),
        lambda a: apply_denoise(a),
        lambda a: apply_sharpen(a),
    ],
)
@pytest.mark.parametrize("kind", ["rgb", "gray", "gray3d"])
def test_methods_keep_shape_and_dtype(fn, kind):
    rgb = scene()
    arr = {"rgb": rgb, "gray": gray_of(rgb), "gray3d": gray_of(rgb)[:, :, None]}[kind]
    out = fn(arr)
    assert out.shape == arr.shape and out.dtype == np.uint8


@pytest.mark.parametrize(
    "fn",
    [
        lambda a: apply_clahe(a),
        lambda a: apply_gamma(a, 1.5),
        lambda a: apply_denoise(a),
        lambda a: apply_sharpen(a),
    ],
)
def test_methods_do_not_modify_their_input(fn):
    img = scene()
    before = img.copy()
    fn(img)
    assert np.array_equal(img, before)


@pytest.mark.parametrize(
    "bad",
    [np.zeros((0, 0, 3), np.uint8), None, "x", np.zeros((8, 8, 4), np.uint8), np.zeros((8, 8, 3), np.float32)],
)
def test_methods_raise_value_error_on_invalid_images(bad):
    for fn in (apply_clahe, lambda a: apply_gamma(a, 1.5), apply_denoise, apply_sharpen):
        with pytest.raises(ValueError):
            fn(bad)


def test_methods_reject_bad_parameters():
    img = scene()
    for call in (
        lambda: apply_gamma(img, 0),
        lambda: apply_gamma(img, float("nan")),
        lambda: apply_clahe(img, clip_limit=-1),
        lambda: apply_clahe(img, tile_grid=0),
        lambda: apply_denoise(img, strength=0),
        lambda: apply_denoise(img, method="magic"),
        lambda: apply_sharpen(img, amount=5),
        lambda: apply_sharpen(img, sigma=0),
        lambda: apply_clahe(img, color_order="HSV"),
    ):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("size", [1, 2, 3, 5, 10])
def test_tiny_images_do_not_crash_the_methods(size):
    img = np.full((size, size, 3), 100, np.uint8)
    for out in (apply_clahe(img), apply_gamma(img, 1.5), apply_denoise(img), apply_sharpen(img)):
        assert out.shape == img.shape and out.dtype == np.uint8


# ============================================== [SYNTHETIC] adaptive policy
def test_policy_leaves_a_good_image_alone():
    img = scene()
    assert assess_image_quality(img).category == GOOD
    res = enhance_adaptive(img)
    assert res.ok and not res.was_enhanced and res.methods_applied == []
    assert np.array_equal(res.enhanced, img)
    assert any("No enhancement recommended" in n for n in res.notes)
    assert res.quality_after is None


def test_policy_picks_gamma_for_dark_image():
    res = enhance_adaptive(dark(scene()))
    assert "gamma" in res.methods_applied
    assert res.enhanced.mean() > res.original.mean()
    step = next(s for s in res.steps if s.name == "gamma")
    assert step.params["gamma"] > 1


def test_policy_picks_gamma_below_one_for_overexposed_image():
    res = enhance_adaptive(bright(scene()))
    step = next(s for s in res.steps if s.name == "gamma")
    assert step.params["gamma"] < 1 and res.enhanced.mean() < res.original.mean()


def test_policy_picks_clahe_for_low_contrast_only():
    img = low_contrast(scene())
    q = assess_image_quality(img)
    assert q.brightness_level == GOOD  # brightness is fine, so gamma is not needed
    res = enhance_adaptive(img, quality=q)
    assert "clahe" in res.methods_applied
    assert "gamma" not in res.methods_applied and "denoise" not in res.methods_applied
    # Note: flattening contrast also lowers the Laplacian-variance blur score, so the
    # blur check can fire too. This is a limitation of the blur metric.


def test_policy_skips_clahe_when_gamma_already_fixed_contrast():
    # dark and flat: brightening alone may restore enough contrast
    res = enhance_adaptive(dark(scene()))
    if "clahe" not in res.methods_applied:
        assert any("CLAHE was skipped" in n for n in res.notes)
    assert res.methods_applied[0] == "gamma"


def test_policy_picks_sharpen_for_blur_only():
    res = enhance_adaptive(blurred(scene()))
    assert res.methods_applied == ["sharpen"]
    assert any("heavy blur" in n for n in res.notes)  # POOR blur note


def test_policy_picks_denoise_for_noisy_image_first():
    res = enhance_adaptive(scene(noise=25))
    assert res.methods_applied[0] == "denoise"
    assert res.estimated_noise_sigma > config.ENHANCEMENT["noise_sigma_denoise_above"]
    assert estimate_noise_sigma(res.enhanced) < res.estimated_noise_sigma * 0.8
    assert res.steps[0].params["strength"] <= config.ENHANCEMENT["denoise_max_strength"]


def test_policy_methods_can_be_disabled():
    res = enhance_adaptive(blurred(scene()), params={"enabled_methods": ("gamma",)})
    assert not res.was_enhanced


def test_policy_thresholds_are_configurable():
    img = scene()
    assert not enhance_adaptive(img).was_enhanced
    res = enhance_adaptive(img, params={"noise_sigma_denoise_above": 0.0, "act_on_levels": ("MODERATE", "POOR")})
    assert res.methods_applied == []  # clean image has sigma 0, which is not above 0.0
    noisy = scene(noise=3)
    res = enhance_adaptive(noisy, params={"noise_sigma_denoise_above": 0.5})
    assert "denoise" in res.methods_applied


def test_policy_uses_supplied_quality_result():
    img = scene()  # actually good...
    q = assess_image_quality(dark(img))  # ...but we pass quality of a dark image
    res = enhance_adaptive(img, quality=q)
    assert res.quality_before is q and "gamma" in res.methods_applied


def test_policy_reports_low_resolution_without_upscaling():
    small = scene(size=30)
    res = enhance_adaptive(small)
    assert res.enhanced.shape == small.shape  # never resized
    assert any("No super-resolution" in n for n in res.notes)
    assert "sharpen" not in res.methods_applied and "denoise" not in res.methods_applied


def test_policy_small_blurry_crop_is_not_sharpened():
    res = enhance_adaptive(blurred(scene(size=32)))
    assert "sharpen" not in res.methods_applied
    assert any("skipped to avoid artifacts" in n for n in res.notes)


def test_policy_records_steps_and_limitation():
    res = enhance_adaptive(dark(scene()))
    assert all(s.name and s.reason and isinstance(s.params, dict) for s in res.steps)
    assert "cannot recover facial information" in res.limitation
    assert res.quality_after is not None and res.quality_after.ok


def test_policy_never_labels_identity():
    res = enhance_adaptive(dark(blurred(scene())))
    assert not any(hasattr(res, a) for a in ("identity", "is_unknown", "rejected", "label"))


# =========================================== [SYNTHETIC] original preservation
def test_original_is_not_modified_by_policy():
    img = dark(blurred(scene(noise=10)))
    before = img.copy()
    res = enhance_adaptive(img)
    assert np.array_equal(img, before)
    assert np.array_equal(res.original, before)
    assert res.enhanced is not img and not np.shares_memory(res.enhanced, img)


def test_result_original_is_a_read_only_copy():
    img = scene()
    res = enhance_adaptive(img)
    assert not np.shares_memory(res.original, img)
    with pytest.raises(ValueError):
        res.original[0, 0, 0] = 1


def test_get_image_returns_copies_for_either_version():
    res = enhance_adaptive(dark(scene()))
    enh, orig = res.get_image(True), res.get_image(False)
    assert np.array_equal(enh, res.enhanced) and np.array_equal(orig, res.original)
    enh[0, 0, 0] ^= 255  # changing the copy must not change the result
    assert not np.array_equal(enh, res.enhanced)


def test_policy_output_shape_dtype_for_all_input_kinds():
    base = dark(scene())
    for arr in (base, gray_of(base), gray_of(base)[:, :, None], base[:, :, ::-1].copy()):
        order = "BGR" if arr is not base and arr.ndim == 3 and arr.shape[2] == 3 else "RGB"
        res = enhance_adaptive(arr, color_order=order)
        assert res.ok and res.enhanced.shape == arr.shape and res.enhanced.dtype == np.uint8
        assert res.original.shape == arr.shape


# =============================================== [SYNTHETIC] invalid input
@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((0, 0, 3), np.uint8),
        np.array([], dtype=np.uint8),
        None,
        42,
        "path.jpg",
        np.zeros((8, 8, 4), np.uint8),
        np.zeros((8, 8, 3), np.float32),
        np.zeros((4, 4, 3, 3), np.uint8),
    ],
)
def test_policy_invalid_input_returns_error(bad):
    res = enhance_adaptive(bad)
    assert isinstance(res, EnhancementResult)
    assert not res.ok and res.error and res.enhanced is None and not res.was_enhanced


def test_policy_bad_color_order_returns_error():
    res = enhance_adaptive(scene(), color_order="HSV")
    assert not res.ok and "color_order" in res.error


@pytest.mark.parametrize("shape", [(1, 1, 3), (2, 2, 3), (2, 40, 3), (1, 1)])
def test_policy_very_small_images_do_not_crash(shape):
    img = np.full(shape, 10, np.uint8)
    res = enhance_adaptive(img)
    assert res.ok and res.enhanced.shape == img.shape and res.enhanced.dtype == np.uint8
    assert not res.was_enhanced


def test_policy_failed_quality_assessment_returns_error_and_unchanged_copy():
    from modules.image_quality import QualityResult

    img = scene()
    res = enhance_adaptive(img, quality=QualityResult(error="broken"))
    assert not res.ok and "broken" in res.error and np.array_equal(res.enhanced, img)


# ==================================================== [MOCKED] integration
def test_enhance_faces_in_image_returns_original_and_enhanced_crops():
    page = np.zeros((200, 200, 3), np.uint8)
    page[20:120, 20:120] = dark(scene(size=100))
    det = FakeDetector(np.array([[20.0, 20.0, 120.0, 120.0]]), np.array([0.99]))
    faces, err = enhance_faces_in_image(page, detector=det)
    assert err is None and len(faces) == 1
    res = faces[0].result
    assert res.ok and res.original.shape == (100, 100, 3) and res.enhanced.shape == (100, 100, 3)
    assert "gamma" in res.methods_applied


def test_enhance_faces_no_face_and_errors(tmp_path):
    img = scene()
    assert enhance_faces_in_image(img, detector=FakeDetector(None, [None])) == ([], None)
    faces, err = enhance_faces_in_image(tmp_path / "nope.jpg", detector=FakeDetector())
    assert faces == [] and "not found" in err


def test_enhance_faces_touches_no_files(tmp_path, monkeypatch):
    monkeypatch.setitem(config.RECOGNITION, "enrollment_file", tmp_path / "db.npz")
    page = scene(size=200)
    det = FakeDetector(np.array([[0.0, 0.0, 100.0, 100.0]]), np.array([0.99]))
    enhance_faces_in_image(page, detector=det)
    assert list(tmp_path.iterdir()) == []


# ======================================================== [REAL FACE]
def test_real_face_enhancement_runs_and_keeps_original():
    path = find_real_face_image()
    if path is None:
        pytest.skip("No real face image. Put one in data/test/ or set FACE_TEST_IMAGE.")
    from modules.face_detection import create_detector

    faces, err = enhance_faces_in_image(path, detector=create_detector(device="cpu"))
    assert err is None and len(faces) >= 1
    res = faces[0].result
    assert res.ok and res.enhanced.shape == res.original.shape
