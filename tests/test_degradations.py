"""Tests for modules/degradations.py (synthetic arrays; they check the transforms only)."""
import numpy as np
import pytest

from modules.degradations import DEFAULT_CONDITIONS, Condition, condition_by_name, degrade, degradation_record


def img(seed=0):
    return np.clip(np.random.default_rng(seed).normal(128, 40, (120, 100, 3)), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("cond", DEFAULT_CONDITIONS, ids=lambda c: c.name)
def test_every_condition_returns_a_new_valid_image_and_preserves_the_original(cond):
    x = img()
    before = x.copy()
    y = degrade(x, cond, seed=1, image_id="abc")
    assert y.dtype == np.uint8 and y.ndim == 3 and y.shape[2] == 3
    assert np.array_equal(x, before) and not np.shares_memory(x, y)


def test_original_is_an_exact_copy():
    x = img()
    assert np.array_equal(degrade(x, condition_by_name("original")), x)


def test_each_degradation_moves_its_measurement_in_the_expected_direction():
    x = img()
    gray = lambda a: a.astype(float).mean(axis=2)
    assert degrade(x, condition_by_name("dark_0.2")).mean() < x.mean() * 0.3
    over = degrade(x, condition_by_name("overexposed_2.5"))
    assert over.mean() > x.mean() and np.mean(over == 255) > 0.5
    assert gray(degrade(x, condition_by_name("low_contrast_0.2"))).std() < gray(x).std() * 0.3
    assert degrade(x, condition_by_name("lowres_0.25")).shape[:2] == (30, 25)
    lap = lambda a: np.abs(np.diff(gray(a), axis=1)).mean()
    assert lap(degrade(x, condition_by_name("blur_sigma4"))) < lap(x) * 0.5
    assert np.abs(degrade(x, condition_by_name("noise_sigma30")).astype(int) - x).mean() > 10


def test_noise_is_reproducible_per_seed_image_and_condition():
    x, c = img(), condition_by_name("noise_sigma15")
    a = degrade(x, c, seed=7, image_id="img1")
    assert np.array_equal(a, degrade(x, c, seed=7, image_id="img1"))
    assert not np.array_equal(a, degrade(x, c, seed=8, image_id="img1"))
    assert not np.array_equal(a, degrade(x, c, seed=7, image_id="img2"))


@pytest.mark.parametrize("bad_img", [np.zeros((0, 0, 3), np.uint8), np.zeros((5, 5), np.uint8),
                                     np.zeros((5, 5, 3), np.float32), "x"])
def test_invalid_images_are_rejected(bad_img):
    with pytest.raises(ValueError):
        degrade(bad_img, condition_by_name("blur_sigma2"))


@pytest.mark.parametrize("cond", [Condition("x", "blur", 0), Condition("x", "dark", 1.5), Condition("x", "overexposed", 0.5),
                                  Condition("x", "low_contrast", 2), Condition("x", "lowres", 1.0),
                                  Condition("x", "noise", -1), Condition("x", "fog", 1)])
def test_invalid_parameters_are_rejected(cond):
    with pytest.raises(ValueError):
        degrade(img(), cond)


def test_degradation_record_logs_parameters_and_effects():
    x = img()
    c = condition_by_name("overexposed_2.5")
    rec = degradation_record(x, degrade(x, c), c)
    assert rec["kind"] == "overexposed" and rec["level"] == 2.5 and rec["clipped_white_share"] > 0.5
    with pytest.raises(KeyError):
        condition_by_name("nope")
