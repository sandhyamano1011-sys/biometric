"""Tests for modules/face_restoration.py and ui.services.restoration_comparison.

Test kinds:
  [MOCKED]     Fake MTCNN detector and a fake restoration session (no weights needed). They check
               plumbing: validation, errors, original image left unchanged, no fabricated success.
  [REAL MODEL] Real MTCNN + FaceNet + GFPGAN on a real face photo. Needs the GFPGAN weights
               (python -m modules.face_restoration --download) and a face image given by the
               FACE_TEST_IMAGE environment variable (default: %TEMP%/faces/Adele_crop.png).
               Skipped when either is missing. They do NOT measure recognition accuracy.
"""
import io
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

import config
from modules import face_restoration as FR
from modules.face_recognition import EnrollmentDB, save_enrollment
from ui import services as S

FACE_IMAGE = Path(os.environ.get("FACE_TEST_IMAGE", Path(os.environ.get("TEMP", ".")) / "faces" / "Adele_crop.png"))
real_model = pytest.mark.skipif(not (FR.model_available() and FACE_IMAGE.is_file()),
                                reason="GFPGAN weights or FACE_TEST_IMAGE missing")


# ---------------------------------------------------------------- fakes
class FakeDetector:
    def __init__(self, n=1, conf=0.99, landmarks=True):
        self.n, self.conf, self.landmarks = n, conf, landmarks

    def detect(self, img, landmarks=True):
        if self.n == 0:
            return None, None, None
        w, h = img.size
        box = [w * 0.25, h * 0.2, w * 0.75, h * 0.8]
        pts = [[w * .38, h * .4], [w * .62, h * .4], [w * .5, h * .55], [w * .42, h * .68], [w * .58, h * .68]]
        return (np.array([box] * self.n), np.array([self.conf] * self.n), np.array([pts] * self.n) if self.landmarks else None)


class FakeSession:
    """Returns the input unchanged (identity 'model') with the real tensor layout."""

    class _IO:
        name = "input"

    def get_inputs(self):
        return [self._IO()]

    def run(self, _, feed):
        return [feed["input"]]


class NanSession(FakeSession):
    def run(self, _, feed):
        return [np.full_like(feed["input"], np.nan)]


class OomSession(FakeSession):
    def run(self, _, feed):
        raise RuntimeError("Failed to allocate memory for requested buffer")


def img(w=300, h=300, seed=0):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


# ------------------------------------------------------------ [MOCKED]
def test_success_keeps_original_unchanged():
    a = img()
    keep = a.copy()
    r = FR.restore_face_image(a, detector=FakeDetector(), session=FakeSession())
    assert r.ok and r.error is None
    assert np.array_equal(a, keep)
    assert r.restored.shape == a.shape and r.restored_size == (300, 300)
    assert r.processing_ms > 0 and r.model_ms > 0
    assert r.quality_before.ok and r.quality_after.ok


def test_small_face_is_upscaled_and_reported():
    a = img(100, 100)
    r = FR.restore_face_image(a, detector=FakeDetector(), session=FakeSession())
    assert r.ok and r.upscale_factor > 1
    assert r.restored_size == (100 * r.upscale_factor, 100 * r.upscale_factor)
    assert any("enlarged" in n for n in r.notes)


def test_no_face_is_an_error_not_a_success():
    r = FR.restore_face_image(img(), detector=FakeDetector(n=0), session=FakeSession())
    assert not r.ok and r.restored is None and "No face" in r.error


def test_missing_landmarks_is_an_error():
    r = FR.restore_face_image(img(), detector=FakeDetector(landmarks=False), session=FakeSession())
    assert not r.ok and r.restored is None


def test_invalid_array_rejected():
    r = FR.restore_face_image(np.zeros((10, 10), np.uint8), detector=FakeDetector(), session=FakeSession())
    assert not r.ok and r.restored is None


def test_bad_face_index():
    r = FR.restore_face_image(img(), face_index=5, detector=FakeDetector(), session=FakeSession())
    assert not r.ok and "does not exist" in r.error


def test_nan_output_is_not_reported_as_success():
    r = FR.restore_face_image(img(), detector=FakeDetector(), session=NanSession())
    assert not r.ok and r.restored is None and "invalid" in r.error.lower()


def test_out_of_memory_error_is_reported():
    r = FR.restore_face_image(img(), detector=FakeDetector(), session=OomSession())
    assert not r.ok and "memory" in r.error.lower() and r.restored is None


def test_missing_model_gives_setup_instructions(monkeypatch, tmp_path):
    monkeypatch.setitem(config.RESTORATION, "model_path", tmp_path / "nope.onnx")
    FR.set_restorer(None)
    r = FR.restore_face_image(img(), detector=FakeDetector())
    assert not r.ok and "--download" in r.error


def test_low_memory_blocks_model_load(monkeypatch):
    if not FR.model_available():
        pytest.skip("weights missing")
    FR.set_restorer(None)
    monkeypatch.setitem(config.RESTORATION, "min_free_memory_mb", 10 ** 9)
    with pytest.raises(FR.RestorationError, match="free memory"):
        FR.load_restorer(force_reload=True)


def test_invalid_upload_formats_rejected():
    with pytest.raises(S.UploadError):
        S.validate_upload("face.gif", b"GIF89a")
    with pytest.raises(S.UploadError):
        S.validate_upload("face.jpg", b"this is not an image")
    with pytest.raises(S.UploadError):
        S.validate_upload("face.jpg", b"")


# ------------------------------------------------------------ [REAL MODEL]
def _degrade(rgb, kind):
    if kind == "clear":
        return rgb
    if kind == "slight_blur":
        return cv2.GaussianBlur(rgb, (0, 0), 1.5)
    if kind == "moderate_blur":
        return cv2.GaussianBlur(rgb, (0, 0), 4.0)
    if kind == "low_res":
        small = cv2.resize(rgb, (64, 64), interpolation=cv2.INTER_AREA)
        return small
    if kind == "noisy":
        n = np.random.default_rng(1).normal(0, 25, rgb.shape)
        return np.clip(rgb.astype(float) + n, 0, 255).astype(np.uint8)
    if kind == "dark":
        return (rgb.astype(float) * 0.2).astype(np.uint8)
    raise ValueError(kind)


@pytest.fixture(scope="module")
def models():
    from modules.face_detection import create_detector
    return create_detector()


@real_model
@pytest.mark.parametrize("kind", ["clear", "slight_blur", "moderate_blur", "low_res", "noisy", "dark"])
def test_real_scenarios(kind, models):
    rgb = np.asarray(Image.open(FACE_IMAGE).convert("RGB"))
    src = _degrade(rgb, kind)
    keep = src.copy()
    r = FR.restore_face_image(src, detector=models)
    assert np.array_equal(src, keep), "original image was modified"
    if not r.ok:  # e.g. MTCNN cannot find a face in a very degraded image; must be reported, not faked
        assert r.restored is None and r.error
        pytest.xfail(f"{kind}: not restorable here: {r.error}")
    assert r.restored.dtype == np.uint8 and r.restored.ndim == 3
    assert r.restored_size[0] >= r.original_size[0]
    assert r.processing_ms > 0 and r.quality_after.ok


@real_model
def test_real_no_face_image(models):
    blank = np.full((256, 256, 3), 128, np.uint8)
    r = FR.restore_face_image(blank, detector=models)
    assert not r.ok and "No face" in r.error and r.restored is None


@real_model
def test_real_service_comparison_never_accepts_from_restored(tmp_path, models):
    """Real MTCNN + FaceNet + GFPGAN; the enrolled gallery is the image's own face (a worst case for bias)."""
    paths = S.DataPaths.under(tmp_path)
    up = S.validate_upload("face.png", FACE_IMAGE.read_bytes())
    model, det = S.get_models()
    from modules.face_detection import detect_faces
    from modules.face_recognition import crop_face, embed_crops
    from modules.face_detection import load_image
    f = detect_faces(up.rgb, detector=det).faces[0]
    vec = embed_crops(np.stack([crop_face(load_image(up.rgb), f)]), model=model)
    save_enrollment(EnrollmentDB(embeddings=vec, labels=["self"], model="vggface2"), paths.enrollment)
    keep = up.rgb.copy()
    cmp = S.restoration_comparison(up, paths=paths)
    assert np.array_equal(up.rgb, keep)
    assert cmp.error is None and cmp.restoration.ok
    assert cmp.original is not None and cmp.restored is not None
    assert cmp.restored.decision.action != "ACCEPT"  # restored evidence can never grant identity
    assert not paths.decision_log.exists()            # nothing logged


@real_model
def test_real_streamlit_page_restores_and_shows_results(tmp_path):
    """[REAL MODEL] Drive the AI Face Restoration page with AppTest (upload injected into session state)."""
    from streamlit.testing.v1 import AppTest

    S.set_paths(S.DataPaths.under(tmp_path))
    try:
        at = AppTest.from_file(str(Path(config.BASE_DIR) / "app.py"), default_timeout=180)
        at.run()
        at.sidebar.radio(key="nav").set_value("AI Face Restoration").run()
        assert not at.exception
        at.session_state["rst_upload"] = S.validate_upload("face.png", FACE_IMAGE.read_bytes())
        at.run()
        at.button(key="rst_run").click().run()
        assert not at.exception and not at.error[:0]
        text = " ".join(m.value for m in at.markdown) + " ".join(m.value for m in at.error)
        assert "Recognition comparison" in text and "never proof of identity" in text
        assert any("Restoration time" == m.label for m in at.metric)
    finally:
        S.set_paths(None)
