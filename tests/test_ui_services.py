"""Integration tests for ui/services.py (the logic behind the Streamlit app).

Test kinds:
  [MOCKED]     Fake MTCNN detector and fake FaceNet model with generated images and synthetic
               512-d vectors. They check that the app wires Steps 2-10 together correctly,
               validates input and protects local data. They say NOTHING about recognition
               accuracy, calibration validity or real-world performance.
  [REAL MODEL] Uses the real pretrained MTCNN + FaceNet on a generated (non-face) image, to show
               the real models run through the app path. Skipped if the weights are unavailable.

Every test writes to a pytest temp folder via DataPaths.under(tmp_path), never to data/.
"""
import io
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import config
from modules.conformal_calibration import CalibrationInput, build_calibration_set, save_calibration
from modules.decision_engine import ACCEPT, CAPTURE_ANOTHER_FRAME, REJECT
from modules.face_recognition import EMBEDDING_DIM, EnrollmentDB, ModelLoadError, save_enrollment
from modules.open_set_recognition import INSUFFICIENT_DATA
from modules.resource_monitor import ModelCache
from ui import services as S


# ---------------------------------------------------------------- fakes
def unit(i):
    v = np.zeros(EMBEDDING_DIM, np.float32)
    v[i] = 1.0
    return v


def stranger(sim, axis):
    v = np.zeros(EMBEDDING_DIM, np.float64)
    v[0], v[axis] = sim, math.sqrt(1 - sim * sim)
    return v.astype(np.float32)


class FakeDetector:
    """Finds a configurable number of faces in any image."""

    def __init__(self, n_faces=1):
        self.n_faces = n_faces

    def detect(self, img, landmarks=False):
        if self.n_faces == 0:
            return None, [None], None
        boxes = np.array([[20.0 + 90 * k, 20.0, 100.0 + 90 * k, 120.0] for k in range(self.n_faces)])
        return boxes, np.array([0.99 - 0.01 * k for k in range(self.n_faces)]), None


class QueueModel(torch.nn.Module):
    """Returns preset embeddings in order (one per face crop); repeats the last one when exhausted."""

    def __init__(self, vectors):
        super().__init__()
        self.vectors = [np.asarray(v, np.float32) for v in vectors]
        self.calls = 0
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, batch):
        out = []
        for _ in range(batch.shape[0]):
            out.append(self.vectors[min(self.calls, len(self.vectors) - 1)])
            self.calls += 1
        return torch.from_numpy(np.stack(out))


def use_models(vectors=(None,), n_faces=1):
    vecs = [unit(1) if v is None else v for v in vectors]
    model, det = QueueModel(vecs), FakeDetector(n_faces)
    S.set_cache(ModelCache(model_loader=lambda: model, detector_loader=lambda: det))
    return model, det


def png_bytes(size=(200, 200), seed=0, mean=128, fmt="PNG"):
    rng = np.random.default_rng(seed)
    arr = np.clip(rng.normal(mean, 50, (size[1], size[0], 3)), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


def upload(seed=0, name="face.png", **kw):
    return S.validate_upload(name, png_bytes(seed=seed, **kw))


@pytest.fixture
def paths(tmp_path):
    p = S.DataPaths.under(tmp_path / "data")
    S.set_paths(p)
    yield p
    S.set_paths(None)
    S.set_cache(None)


def make_gallery(paths, labels=("alice", "bob", "carol")):
    save_enrollment(EnrollmentDB(np.stack([unit(i) for i in range(len(labels))]), list(labels), "vggface2"), paths.enrollment)


def make_calibration(paths, n=30):
    from modules.face_recognition import load_enrollment

    cal = build_calibration_set(
        [CalibrationInput(f"c{i}", f"stranger_{i}", stranger(0.02 * i, 200 + i), "GOOD") for i in range(n)],
        load_enrollment(paths.enrollment)).calibration_set
    save_calibration(cal, paths.calibration)
    return cal


def files_in(root):
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("*") if p.is_file())


# =========================================================== uploads [MOCKED]
def test_valid_png_and_jpeg_uploads_are_decoded_in_memory():
    up = S.validate_upload("photo.png", png_bytes())
    assert up.rgb.shape == (200, 200, 3) and up.rgb.dtype == np.uint8 and up.image_format == "PNG"
    assert len(up.sha256) == 64 and up.size_bytes > 0
    jpg = S.validate_upload("photo.JPG", png_bytes(fmt="JPEG"))
    assert jpg.image_format == "JPEG"


@pytest.mark.parametrize("name", ["face.gif", "face.exe", "face", "face.png.exe", "face.svg"])
def test_disallowed_extensions_are_rejected(name):
    with pytest.raises(S.UploadError, match="not allowed"):
        S.validate_upload(name, png_bytes())


def test_empty_oversized_and_fake_files_are_rejected(monkeypatch):
    with pytest.raises(S.UploadError, match="empty"):
        S.validate_upload("a.png", b"")
    monkeypatch.setitem(config.UI, "max_upload_mb", 0)
    with pytest.raises(S.UploadError, match="limit"):
        S.validate_upload("a.png", png_bytes())
    monkeypatch.setitem(config.UI, "max_upload_mb", 10)
    with pytest.raises(S.UploadError, match="could not be read"):
        S.validate_upload("a.png", b"this is not an image at all")
    with pytest.raises(S.UploadError):
        S.validate_upload("a.png", png_bytes()[:200])  # truncated file


def test_content_type_is_checked_not_only_the_name():
    buf = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buf, format="GIF")
    with pytest.raises(S.UploadError, match="not an allowed image format"):
        S.validate_upload("disguised.png", buf.getvalue())


def test_huge_pixel_counts_are_rejected(monkeypatch):
    monkeypatch.setitem(config.UI, "max_image_pixels", 100 * 100)
    with pytest.raises(S.UploadError, match="pixels"):
        S.validate_upload("big.png", png_bytes(size=(150, 150)))


def test_unsafe_file_names_are_neutralised_for_display():
    up = S.validate_upload("..\\..\\Windows\\evil<script>.png", png_bytes())
    assert up.name == "evil_script_.png" and "\\" not in up.name and "/" not in up.name


def test_exif_orientation_is_applied():
    img = Image.fromarray(np.zeros((40, 80, 3), np.uint8))
    exif = img.getexif()
    exif[0x0112] = 6  # rotate 90 degrees
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    assert S.validate_upload("r.jpg", buf.getvalue()).rgb.shape[:2] == (80, 40)


# ========================================================= models [MOCKED]
def test_model_loading_failure_gives_a_readable_message(paths):
    def boom():
        raise ModelLoadError("Could not load FaceNet 'vggface2' model: no internet")

    S.set_cache(ModelCache(model_loader=boom, detector_loader=lambda: FakeDetector()))
    with pytest.raises(S.ModelUnavailable, match="downloaded once"):
        S.get_models()
    rep = S.analyze_image(upload(), paths=paths)
    assert rep.error and "no internet" in rep.error
    out = S.enroll(upload(), "alice", consent=True, paths=paths)
    assert not out.ok and "no internet" in out.message and not paths.enrollment.exists()


def test_models_are_loaded_once_and_reused(paths):
    loads = []

    def loader():
        loads.append(1)
        return QueueModel([unit(1)])

    S.set_cache(ModelCache(model_loader=loader, detector_loader=lambda: FakeDetector()))
    make_gallery(paths)
    for _ in range(3):
        S.analyze_image(upload(), paths=paths)
    assert loads == [1] and S.model_status()["loaded"] == ["facenet", "mtcnn"]


# ======================================================= enrollment [MOCKED]
def test_enrollment_success_stores_embedding_and_label_only(paths):
    use_models([unit(4)])
    out = S.enroll(upload(), "person_001", consent=True, paths=paths)
    assert out.ok and out.samples_for_label == 1
    summary = S.enrollment_summary(paths)
    assert summary.identities == {"person_001": 1}
    with np.load(paths.enrollment, allow_pickle=False) as d:
        assert sorted(d.files) == ["embeddings", "labels", "model"]
    assert files_in(paths.enrollment.parent.parent) == ["enrollment/enrollment_db.npz"]  # no image written


def test_enrollment_requires_consent_and_a_valid_label(paths):
    use_models()
    assert "permission" in S.enroll(upload(), "alice", consent=False, paths=paths).message
    for bad in ["", "   ", "x" * 101, "bad/label", "tab\tlabel", "<script>"]:
        assert not S.enroll(upload(), bad, consent=True, paths=paths).ok
    assert not S.enroll(None, "alice", consent=True, paths=paths).ok
    assert not paths.enrollment.exists()


def test_duplicate_submission_is_blocked(paths):
    use_models([unit(4), unit(5)])
    seen = set()
    first = S.enroll(upload(), "alice", consent=True, already_submitted=seen, paths=paths)
    second = S.enroll(upload(), "alice", consent=True, confirm_existing_label=True, already_submitted=seen, paths=paths)
    assert first.ok and not second.ok and "already enrolled" in second.message
    assert S.enrollment_summary(paths).total_samples == 1


def test_existing_label_needs_confirmation_and_keeps_its_original_spelling(paths):
    use_models([unit(4), unit(5)])
    assert S.enroll(upload(0), "Alice", consent=True, paths=paths).ok
    out = S.enroll(upload(1), "alice", consent=True, paths=paths)
    assert not out.ok and out.needs_confirmation and S.enrollment_summary(paths).total_samples == 1
    out = S.enroll(upload(1), "alice", consent=True, confirm_existing_label=True, paths=paths)
    assert out.ok and S.enrollment_summary(paths).identities == {"Alice": 2}


def test_enrollment_warns_that_calibration_becomes_stale(paths):
    use_models([unit(7)])
    make_gallery(paths)
    make_calibration(paths)
    assert S.calibration_status(paths).state == "READY"
    out = S.enroll(upload(), "dave", consent=True, paths=paths)
    assert not out.ok and any("calibration" in n for n in out.needs_confirmation)
    out = S.enroll(upload(), "dave", consent=True, confirm_calibration_reset=True, paths=paths)
    assert out.ok and out.calibration_now_stale and S.calibration_status(paths).state == "STALE"


def test_enrollment_rejects_no_face_and_multiple_faces(paths):
    use_models(n_faces=0)
    assert "No face" in S.enroll(upload(), "alice", consent=True, paths=paths).message
    use_models([unit(1), unit(2)], n_faces=2)
    assert "exactly one" in S.enroll(upload(), "alice", consent=True, paths=paths).message
    assert not paths.enrollment.exists()


def test_corrupt_enrollment_file_is_never_overwritten(paths):
    use_models()
    paths.enrollment.parent.mkdir(parents=True)
    paths.enrollment.write_bytes(b"corrupt")
    out = S.enroll(upload(), "alice", consent=True, paths=paths)
    assert not out.ok and "untouched" in out.message and paths.enrollment.read_bytes() == b"corrupt"


def test_detect_preview_reports_faces_or_errors(paths):
    use_models(n_faces=2)
    faces, err = S.detect_preview(upload())
    assert err is None and len(faces) == 2
    boxed = S.draw_faces(upload().rgb, faces, highlight=0)
    assert boxed.shape == upload().rgb.shape and not np.array_equal(boxed, upload().rgb)


# ====================================================== calibration [MOCKED]
def test_calibration_status_states(paths):
    assert S.calibration_status(paths).state == "MISSING"
    paths.calibration.parent.mkdir(parents=True)
    paths.calibration.write_text("not json")
    assert S.calibration_status(paths).state == "INVALID"
    paths.calibration.unlink()
    make_gallery(paths)
    make_calibration(paths, n=5)
    st = S.calibration_status(paths)
    assert st.state == "INSUFFICIENT" and "at least 19" in st.message and not st.usable
    make_calibration(paths, n=25)
    st = S.calibration_status(paths)
    assert st.state == "READY" and st.usable and st.n_samples == 25 and st.counts_by_category["GOOD"] == 25
    assert st.category_sufficient == {"GOOD": True, "MODERATE": False, "POOR": False} and not st.built_on_enhanced
    paths.enrollment.unlink()
    assert S.calibration_status(paths).state == "NO_ENROLLMENT"


def test_prepare_calibration_samples_validates_identity_and_faces(paths):
    make_gallery(paths)
    use_models([stranger(0.1, 300), stranger(0.2, 301)])
    with pytest.raises(ValueError, match="pseudonymous"):
        S.prepare_calibration_samples("bad id!", [upload()], paths=paths)
    with pytest.raises(ValueError, match="NOT enrolled"):
        S.prepare_calibration_samples("ALICE", [upload()], paths=paths)
    added, skipped = S.prepare_calibration_samples("stranger_a", [upload(0), upload(0), upload(1)], paths=paths)
    assert len(added) == 2 and skipped == [("face.png", "the same image was already added")]
    assert all(a.identity == "stranger_a" and a.quality_category in ("GOOD", "MODERATE", "POOR") for a in added)
    again, skipped2 = S.prepare_calibration_samples("stranger_a", [upload(0)], existing=added, paths=paths)
    assert again == [] and skipped2
    use_models(n_faces=2)
    added, skipped = S.prepare_calibration_samples("stranger_b", [upload(5)], paths=paths)
    assert added == [] and "exactly one" in skipped[0][1]


def test_calibration_needs_an_enrolled_gallery(paths):
    use_models()
    with pytest.raises(ValueError, match="Enroll the gallery first"):
        S.prepare_calibration_samples("stranger_a", [upload()], paths=paths)


def test_build_and_save_calibration_from_pending_samples(paths):
    make_gallery(paths)
    pending = [CalibrationInput(f"s_{i}", f"stranger_{i % 5}", stranger(0.02 * i, 200 + i), "GOOD") for i in range(20)]
    out = S.build_calibration_from_uploads(pending, paths=paths)
    assert out.ok and out.n_saved == 20 and paths.calibration.exists()
    assert S.calibration_status(paths).state == "READY"
    saved = json.loads(paths.calibration.read_text(encoding="utf-8"))
    assert "embedding" not in json.dumps(saved["samples"])  # only scores are stored


def test_existing_calibration_is_not_overwritten_without_confirmation_and_is_backed_up(paths):
    make_gallery(paths)
    make_calibration(paths)
    before = paths.calibration.read_bytes()
    pending = [CalibrationInput(f"n_{i}", f"other_{i}", stranger(0.03 * i, 250 + i), "GOOD") for i in range(20)]
    out = S.build_calibration_from_uploads(pending, overwrite_confirmed=False, paths=paths)
    assert not out.ok and "Confirm" in out.message and paths.calibration.read_bytes() == before
    out = S.build_calibration_from_uploads(pending, overwrite_confirmed=True, paths=paths)
    assert out.ok and out.backup and Path(out.backup).read_bytes() == before
    assert Path(out.backup).parent == paths.trash


def test_empty_pending_or_only_enrolled_identities_save_nothing(paths):
    make_gallery(paths)
    assert not S.build_calibration_from_uploads([], paths=paths).ok
    only_enrolled = [CalibrationInput("x", "alice", stranger(0.1, 300), "GOOD")]
    out = S.build_calibration_from_uploads(only_enrolled, paths=paths)
    assert not out.ok and out.skipped and not paths.calibration.exists()


def test_build_calibration_from_folder(paths):
    make_gallery(paths)
    for person, n in [("stranger_1", 2), ("alice", 1)]:
        d = paths.calibration_images / person
        d.mkdir(parents=True)
        for k in range(n):
            (d / f"{k}.png").write_bytes(png_bytes(seed=k))
    use_models([unit(5), stranger(0.1, 301), stranger(0.2, 302)])  # folders read alphabetically: alice first
    out = S.build_calibration_from_folder(paths=paths)
    assert out.ok and out.n_saved == 2 and any("enrolled" in why for _, why in out.skipped)


def test_separation_report_flags_overlaps(paths):
    make_gallery(paths)
    cal = make_calibration(paths)
    (paths.test_images / "stranger_3").mkdir(parents=True)
    rep = S.separation_report(cal, ["bob", "test_x"], paths)
    assert rep["calibration_vs_enrolled_overlap"] == []
    assert rep["calibration_vs_test_overlap"] == ["stranger_3"]
    assert rep["test_vs_enrolled_overlap"] == ["bob"]
    assert rep["high_similarity_calibration_samples"] == sum(1 for s in cal.samples if s.max_similarity >= 0.5)
    assert S.parse_identity_list("a, b\nc;a") == ["a", "b", "c"]


# ====================================================== recognition [MOCKED]
def test_recognition_without_gallery_is_insufficient_data(paths):
    use_models([unit(1)])
    rep = S.analyze_image(upload(), paths=paths)
    assert rep.error is None and rep.original.open_set.outcome == INSUFFICIENT_DATA
    assert rep.original.decision.action == CAPTURE_ANOTHER_FRAME and rep.calibration_state == "MISSING"


def test_recognition_without_calibration_never_accepts(paths):
    make_gallery(paths)
    use_models([unit(1)])
    rep = S.analyze_image(upload(), paths=paths)
    d = rep.original.decision
    assert rep.original.open_set.best_candidate == "bob" and rep.original.conformal is None
    assert d.action == CAPTURE_ANOTHER_FRAME and "conformal" in d.reason.lower()


def test_recognition_with_ready_calibration_accepts_a_synthetic_match(paths):
    make_gallery(paths)
    make_calibration(paths)
    use_models([unit(1)])
    rep = S.analyze_image(upload(), paths=paths)
    d = rep.original.decision
    assert d.action == ACCEPT and d.candidate == "bob" and d.p_value == pytest.approx(1 / 31)
    names = [s.name for s in rep.stages]
    for stage in ("detection", "embedding", "quality", "open_set", "conformal", "decision", "total"):
        assert stage in names
    assert rep.total_ms > 0


def test_recognition_rejects_a_synthetic_stranger(paths):
    make_gallery(paths)
    make_calibration(paths)
    use_models([stranger(0.05, 400)])
    d = S.analyze_image(upload(), paths=paths).original.decision
    assert d.action == REJECT and d.rejected_for_unknown_person_evidence


def test_enhanced_evidence_is_kept_separate_and_not_compared_with_original_calibration(paths):
    make_gallery(paths)
    make_calibration(paths)
    use_models([unit(1), unit(1)])
    rep = S.analyze_image(upload(mean=30), enhance=True, paths=paths)  # dark image: enhancement applies
    assert rep.enhancement is not None and rep.enhancement.was_enhanced
    assert not np.array_equal(rep.enhancement.enhanced, rep.enhancement.original)
    assert np.array_equal(rep.enhancement.original, rep.crop)  # original kept unchanged
    assert rep.enhanced is not None and rep.enhanced.decision.reason_code == "CAPTURE_CALIBRATION_NOT_COMPARABLE"
    assert rep.enhanced.decision.action != ACCEPT and rep.enhanced.decision.enhancement_retries_used == 1


def test_enhancement_not_needed_is_reported(paths):
    from tests.test_image_enhancement import scene

    make_gallery(paths)
    use_models([unit(1)])
    buf = io.BytesIO()
    Image.fromarray(scene(size=200)).save(buf, format="PNG")  # clean, sharp, well-exposed synthetic picture
    rep = S.analyze_image(S.validate_upload("clean.png", buf.getvalue()), enhance=True, paths=paths)
    assert rep.quality.category == "GOOD"
    assert rep.enhancement is not None and not rep.enhancement.was_enhanced and rep.enhanced is None
    assert any("No enhancement" in n for n in rep.notes)


def test_recognition_handles_no_face_and_bad_face_index(paths):
    make_gallery(paths)
    use_models(n_faces=0)
    assert "No face" in S.analyze_image(upload(), paths=paths).error
    use_models([unit(1), unit(2)], n_faces=2)
    assert "does not exist" in S.analyze_image(upload(), face_index=5, paths=paths).error
    rep = S.analyze_image(upload(), face_index=1, paths=paths)
    assert rep.face_index == 1 and len(rep.faces) == 2


def test_quality_mode_without_enough_category_samples_reports_missing_p_value(paths):
    make_gallery(paths)
    make_calibration(paths)  # all GOOD
    use_models([unit(1)])
    rep = S.analyze_image(upload(mean=25), conformal_mode="quality", paths=paths)  # dark -> not GOOD
    assert rep.quality.category in ("MODERATE", "POOR")
    assert rep.original.conformal.p_value is None and "Insufficient" in rep.original.conformal.error
    assert "no other category" in rep.original.conformal.error  # no silent fallback to GOOD or pooled
    assert rep.original.decision.action != ACCEPT


def test_logs_hold_no_images_embeddings_or_labels(paths):
    make_gallery(paths)
    make_calibration(paths)
    use_models([unit(1)])
    S.analyze_image(upload(), paths=paths)
    dec = paths.decision_log.read_text(encoding="utf-8")
    res = paths.resource_log.read_text(encoding="utf-8")
    assert "bob" not in dec and "bob" not in res and "face.png" not in dec + res
    assert '"embedding' not in dec and "rgb" not in res
    assert not any(p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp") for p in Path(paths.trash).parent.rglob("*"))


def test_logging_can_be_disabled(paths):
    make_gallery(paths)
    use_models([unit(1)])
    S.analyze_image(upload(), log=False, paths=paths)
    assert not paths.decision_log.exists() and not paths.resource_log.exists()


# ========================================================= sequence [MOCKED]
def test_sequence_needs_ready_calibration(paths):
    make_gallery(paths)
    use_models([unit(1)])
    mgr, session, frames, err = S.analyze_sequence([upload(0), upload(1)], paths=paths)
    assert mgr is None and "ready calibration" in err


def test_sequence_accepts_after_two_consistent_frames(paths):
    make_gallery(paths)
    make_calibration(paths)
    use_models([unit(1)])
    mgr, session, frames, err = S.analyze_sequence([upload(i) for i in range(4)], paths=paths)
    assert err is None and mgr.last_decision.action == ACCEPT and mgr.frames_processed == 2 and len(frames) == 2
    assert paths.sequential_log.exists() and "bob" not in paths.sequential_log.read_text(encoding="utf-8")


# ======================================================= history & data ops
def test_history_reads_logged_summaries_newest_first(paths):
    make_gallery(paths)
    make_calibration(paths)
    use_models([unit(1), stranger(0.05, 400)])
    S.analyze_image(upload(0), paths=paths)
    S.analyze_image(upload(1), paths=paths)
    hist = S.read_history(paths)
    assert [r["action"] for r in hist["decisions"]] == [REJECT, ACCEPT]
    assert set(hist["decisions"][0]) >= {"timestamp", "action", "similarity", "p_value", "quality_category"}
    assert len(hist["resources"]) == 2 and hist["resources"][0]["energy_status"] == "UNAVAILABLE"


def test_move_to_trash_needs_the_typed_word_and_is_reversible(paths):
    make_gallery(paths)
    original = paths.enrollment.read_bytes()
    with pytest.raises(S.ConfirmationRequired):
        S.move_to_trash("enrollment", "delete", paths)
    assert paths.enrollment.exists()
    target = S.move_to_trash("enrollment", "DELETE", paths)
    assert not paths.enrollment.exists() and target.read_bytes() == original and target.parent == paths.trash
    with pytest.raises(FileNotFoundError):
        S.move_to_trash("enrollment", "DELETE", paths)
    with pytest.raises(ValueError):
        S.move_to_trash("../../config.py", "DELETE", paths)


def test_inventory_lists_local_files(paths):
    make_gallery(paths)
    inv = {r["item"]: r for r in S.local_data_inventory(paths)}
    assert inv["Enrollment gallery"]["exists"] and not inv["Calibration scores"]["exists"]


def test_services_make_no_network_calls(paths, monkeypatch):
    import socket

    def no_network(*a, **k):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    make_gallery(paths)
    make_calibration(paths)
    use_models([unit(1)])
    assert S.analyze_image(upload(), paths=paths).original.decision.action == ACCEPT


# ======================================================== [REAL MODEL]
def test_real_models_run_through_the_app_path(paths):
    S.set_cache(None)
    try:
        S.get_models()
    except S.ModelUnavailable as exc:
        pytest.skip(f"Real weights unavailable: {exc}")
    make_gallery(paths)
    rep = S.analyze_image(upload(), paths=paths)
    # A generated noise image normally contains no face; either way the path must not crash.
    assert rep.error is None or "No face" in rep.error
    assert any(s.name == "detection" for s in rep.stages)
