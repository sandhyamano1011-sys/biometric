"""Tests for modules/open_set_recognition.py.

Test kinds:
  [SYNTHETIC]  Hand-made 512-d vectors (unit axes and mixtures). They check the
               decision logic, validation and error handling. They say NOTHING
               about real-world biometric accuracy, error rates, or whether the
               provisional threshold is a sensible value.
  [MOCKED]     Fake detector + fake FaceNet with a synthetic image, to test the
               image path and the enrollment file handling.
  [REAL FACE]  Need real weights and a real face photo. Skipped unless a photo is
               found in data/test/ (.jpg/.jpeg/.png) or FACE_TEST_IMAGE is set.

All files are written to pytest temp folders, never to data/enrollment/.
"""
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import config
from modules import open_set_recognition as osr
from modules.face_recognition import EMBEDDING_DIM, EnrollmentDB, enroll_person, save_enrollment
from modules.open_set_recognition import (
    INSUFFICIENT_DATA,
    KNOWN_CANDIDATE,
    UNKNOWN_CANDIDATE,
    EmbeddingValidationError,
    clean_enrollment,
    recognize_embedding,
    recognize_image,
    validate_embedding,
)


# ---------------------------------------------------------------- helpers
def unit(i):
    v = np.zeros(EMBEDDING_DIM, np.float32)
    v[i] = 1.0
    return v


def mix(i, j, w=0.5):
    """Unit vector between axis i and axis j. cosine with unit(i) = (1-w)/norm."""
    v = (1 - w) * unit(i) + w * unit(j)
    return v / np.linalg.norm(v)


def db(labels, vectors, model="vggface2"):
    return EnrollmentDB(np.stack(vectors).astype(np.float32), list(labels), model)


@pytest.fixture
def gallery():
    """Three identities on separate axes; 'alice' has two samples."""
    return db(["alice", "bob", "carol", "alice"], [unit(0), unit(1), unit(2), mix(0, 3, 0.2)])


T = 0.5  # test threshold, passed explicitly


# ===================================== [SYNTHETIC] 1. query matches a candidate
def test_query_matching_an_enrolled_identity_is_known_candidate(gallery):
    res = recognize_embedding(unit(1), enrollment=gallery, threshold=T)
    assert res.outcome == KNOWN_CANDIDATE and res.is_known_candidate
    assert res.best_candidate == "bob" and res.best_score == pytest.approx(1.0)
    assert "not proof of identity" in res.reason


# ====================================== [SYNTHETIC] 2. no candidate matches
def test_query_far_from_everyone_is_unknown_candidate(gallery):
    res = recognize_embedding(unit(100), enrollment=gallery, threshold=T)
    assert res.outcome == UNKNOWN_CANDIDATE and not res.is_known_candidate
    assert res.best_score == pytest.approx(0.0)
    assert res.best_candidate is not None  # closest identity is reported, but is not a match
    assert "does not prove" in res.reason


# ============================================ [SYNTHETIC] 3. multiple identities
def test_all_identities_are_scored(gallery):
    res = recognize_embedding(mix(0, 1), enrollment=gallery, threshold=T)
    assert {c.label for c in res.candidates} == {"alice", "bob", "carol"}
    assert res.num_enrolled_identities == 3 and res.num_enrolled_samples == 4
    assert [c.label for c in res.other_candidates] == [c.label for c in res.candidates[1:]]
    assert len(res.other_candidates) == 2


# ======================================= [SYNTHETIC] 4. multiple samples per identity
def test_identity_score_is_its_best_sample(gallery):
    # second alice sample is mostly axis 0 with some axis 3; query along axis 3
    res = recognize_embedding(unit(3), enrollment=gallery, threshold=0.1)
    alice = next(c for c in res.candidates if c.label == "alice")
    assert alice.num_samples == 2
    expected = float(mix(0, 3, 0.2) @ unit(3))
    assert alice.score == pytest.approx(expected, abs=1e-5) and alice.score > 0.2


def test_one_good_sample_is_enough_for_known_candidate():
    g = db(["alice", "alice"], [unit(0), unit(5)])
    assert recognize_embedding(unit(5), enrollment=g, threshold=T).best_candidate == "alice"
    assert recognize_embedding(unit(5), enrollment=g, threshold=T).outcome == KNOWN_CANDIDATE


# ================================================ [SYNTHETIC] 5-7. query validation
@pytest.mark.parametrize("dim", [1, 128, 511, 513, 1024])
def test_wrong_dimension_is_insufficient_data(gallery, dim):
    res = recognize_embedding(np.ones(dim), enrollment=gallery, threshold=T)
    assert res.outcome == INSUFFICIENT_DATA and "512" in res.reason
    assert res.best_candidate is None and res.candidates == []


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_nan_or_inf_embedding_is_insufficient_data(gallery, bad_value):
    v = unit(0)
    v[7] = bad_value
    res = recognize_embedding(v, enrollment=gallery, threshold=T)
    assert res.outcome == INSUFFICIENT_DATA and "NaN or infinite" in res.reason


def test_zero_vector_is_insufficient_data(gallery):
    res = recognize_embedding(np.zeros(EMBEDDING_DIM), enrollment=gallery, threshold=T)
    assert res.outcome == INSUFFICIENT_DATA and "zero vector" in res.reason


@pytest.mark.parametrize("bad", [None, [], "abc", [["a"] * 512], np.zeros((2, 512)), np.zeros((4, 4, 4))])
def test_other_invalid_queries_never_raise(gallery, bad):
    res = recognize_embedding(bad, enrollment=gallery, threshold=T)
    assert res.outcome == INSUFFICIENT_DATA


def test_validate_embedding_accepts_row_vector_and_normalises():
    out = validate_embedding(np.full((1, EMBEDDING_DIM), 3.0))
    assert out.shape == (EMBEDDING_DIM,) and np.linalg.norm(out) == pytest.approx(1.0, abs=1e-6)
    with pytest.raises(EmbeddingValidationError):
        validate_embedding(np.ones(10))


def test_query_scale_does_not_change_scores(gallery):
    a = recognize_embedding(unit(0), enrollment=gallery, threshold=T)
    b = recognize_embedding(unit(0) * 1000, enrollment=gallery, threshold=T)
    assert [c.score for c in a.candidates] == pytest.approx([c.score for c in b.candidates])


# ============================================ [SYNTHETIC] 8-9. enrollment problems
def test_empty_enrollment_is_insufficient_data():
    empty = EnrollmentDB(np.zeros((0, EMBEDDING_DIM), np.float32), [], "vggface2")
    res = recognize_embedding(unit(0), enrollment=empty, threshold=T)
    assert res.outcome == INSUFFICIENT_DATA and "empty" in res.reason.lower()


def test_missing_enrollment_file_is_insufficient_data(tmp_path):
    res = recognize_embedding(unit(0), enrollment_path=tmp_path / "missing.npz", threshold=T)
    assert res.outcome == INSUFFICIENT_DATA and "No enrollment data found" in res.reason


def test_corrupt_enrollment_file_is_insufficient_data(tmp_path):
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"garbage")
    res = recognize_embedding(unit(0), enrollment_path=bad, threshold=T)
    assert res.outcome == INSUFFICIENT_DATA and "unreadable" in res.reason


def test_enrollment_with_incompatible_dimension_is_insufficient_data():
    wrong = EnrollmentDB(np.ones((2, 128), np.float32), ["a", "b"], "vggface2")
    res = recognize_embedding(unit(0), enrollment=wrong, threshold=T)
    assert res.outcome == INSUFFICIENT_DATA and "incompatible" in res.reason


def test_enrollment_length_mismatch_and_none_are_insufficient_data():
    mismatch = EnrollmentDB(np.ones((3, EMBEDDING_DIM), np.float32), ["a"], "vggface2")
    assert recognize_embedding(unit(0), enrollment=mismatch, threshold=T).outcome == INSUFFICIENT_DATA
    assert clean_enrollment(None)[0] is None


def test_corrupted_rows_are_skipped_and_reported():
    bad_nan = unit(2)
    bad_nan[0] = np.nan
    g = db(["alice", "nan_person", "zero_person", "", "bob"], [unit(0), bad_nan, np.zeros(EMBEDDING_DIM), unit(4), unit(1)])
    res = recognize_embedding(unit(0), enrollment=g, threshold=T)
    assert res.outcome == KNOWN_CANDIDATE and res.skipped_records == 3
    assert {c.label for c in res.candidates} == {"alice", "bob"}
    assert any("skipped" in w for w in res.warnings)


def test_all_rows_corrupted_is_insufficient_data():
    g = db(["a", "b"], [np.zeros(EMBEDDING_DIM), np.full(EMBEDDING_DIM, np.nan)])
    res = recognize_embedding(unit(0), enrollment=g, threshold=T)
    assert res.outcome == INSUFFICIENT_DATA and res.skipped_records == 2


def test_unnormalised_enrollment_rows_are_normalised_consistently():
    g = db(["alice", "bob"], [unit(0) * 50, unit(1) * 0.01])
    res = recognize_embedding(unit(0), enrollment=g, threshold=T)
    assert res.best_score == pytest.approx(1.0) and res.candidates[1].score == pytest.approx(0.0)


def test_model_mismatch_gives_warning():
    g = db(["a"], [unit(0)], model="casia-webface")
    res = recognize_embedding(unit(0), enrollment=g, threshold=T)
    assert any("not comparable" in w for w in res.warnings)


# ========================================================= [SYNTHETIC] 10. ordering
def test_scores_are_sorted_high_to_low(gallery):
    q = unit(0) * 0.7 + unit(1) * 0.5 + unit(2) * 0.2
    res = recognize_embedding(q, enrollment=gallery, threshold=T)
    scores = [c.score for c in res.candidates]
    assert scores == sorted(scores, reverse=True)
    assert [c.label for c in res.candidates][:3] == ["alice", "bob", "carol"]
    assert res.best_candidate == res.candidates[0].label and res.best_score == scores[0]


# ===================================================== [SYNTHETIC] 11. threshold
def test_threshold_controls_the_outcome(gallery):
    q = mix(0, 100, 0.5)  # cosine with alice's axis-0 sample is about 0.707
    assert recognize_embedding(q, enrollment=gallery, threshold=0.6).outcome == KNOWN_CANDIDATE
    assert recognize_embedding(q, enrollment=gallery, threshold=0.8).outcome == UNKNOWN_CANDIDATE


def test_score_equal_to_threshold_counts_as_known(gallery):
    assert recognize_embedding(unit(0), enrollment=gallery, threshold=1.0).outcome == KNOWN_CANDIDATE


def test_threshold_default_comes_from_config(gallery, monkeypatch):
    q = mix(0, 100, 0.5)
    monkeypatch.setitem(config.OPEN_SET, "provisional_threshold", 0.6)
    assert recognize_embedding(q, enrollment=gallery).threshold == 0.6
    monkeypatch.setitem(config.OPEN_SET, "provisional_threshold", 0.9)
    assert recognize_embedding(q, enrollment=gallery).outcome == UNKNOWN_CANDIDATE


@pytest.mark.parametrize("bad", [None, "high", float("nan"), 2.0, -5])
def test_invalid_threshold_is_insufficient_data_not_a_guess(gallery, bad):
    res = recognize_embedding(unit(0), enrollment=gallery, threshold=bad)
    assert res.outcome == INSUFFICIENT_DATA and "threshold" in res.reason and res.threshold is None


def test_results_are_always_labelled_provisional(gallery):
    for q in (unit(0), unit(100), np.zeros(EMBEDDING_DIM)):
        res = recognize_embedding(q, enrollment=gallery, threshold=T)
        assert res.provisional is True and res.threshold_validated is False
    assert "unvalidated" in " ".join(recognize_embedding(unit(0), enrollment=gallery, threshold=T).warnings)


def test_ambiguous_top_scores_get_a_warning():
    g = db(["alice", "bob"], [unit(0), unit(1)])
    res = recognize_embedding(mix(0, 1), enrollment=g, threshold=0.5)  # both about 0.707
    assert res.outcome == KNOWN_CANDIDATE and any("Ambiguous" in w for w in res.warnings)


# ======================================================= [SYNTHETIC] 12. insufficient data
def test_insufficient_data_result_has_no_identity_claims():
    res = recognize_embedding(None, enrollment=None, enrollment_path=Path("nowhere.npz"), threshold=T)
    assert res.outcome == INSUFFICIENT_DATA
    assert res.best_candidate is None and res.best_score is None and res.candidates == []
    assert "No comparison was made" in res.reason


# ============================== [SYNTHETIC] quality is context only, never the outcome
@pytest.mark.parametrize("category", ["GOOD", "MODERATE", "POOR", None])
def test_quality_never_changes_the_outcome(gallery, category):
    for q in (unit(1), unit(100)):
        base = recognize_embedding(q, enrollment=gallery, threshold=T)
        with_q = recognize_embedding(q, enrollment=gallery, threshold=T, quality_category=category)
        assert with_q.outcome == base.outcome and with_q.best_score == base.best_score


def test_poor_quality_adds_caution_not_unknown_status(gallery):
    res = recognize_embedding(unit(1), enrollment=gallery, threshold=T, quality_category="POOR")
    assert res.outcome == KNOWN_CANDIDATE
    assert any("poor image quality" in w for w in res.warnings)


# ============================================================== [MOCKED]
class FakeDetector:
    def __init__(self, boxes=None, probs=None):
        self.boxes, self.probs = boxes, probs

    def detect(self, img, landmarks=False):
        return self.boxes, self.probs, None


class FakeModel:
    def __init__(self, vectors):
        self.vectors = np.asarray(vectors, np.float32)

    def __call__(self, batch):
        return torch.from_numpy(self.vectors[: batch.shape[0]])


def one_face():
    return FakeDetector(np.array([[20.0, 20.0, 120.0, 140.0]]), np.array([0.99]))


@pytest.fixture
def image_path(tmp_path):
    p = tmp_path / "img.png"
    Image.new("RGB", (200, 200), (120, 120, 120)).save(p)
    return p


def test_recognize_image_end_to_end_with_stored_enrollment(image_path, tmp_path):
    path = tmp_path / "db.npz"
    enroll_person("alice", image_path, FakeModel([unit(0)]), one_face(), path)
    enroll_person("bob", image_path, FakeModel([unit(1)]), one_face(), path)
    before = path.read_bytes()

    out = recognize_image(image_path, FakeModel([unit(1)]), one_face(), enrollment_path=path, threshold=T)
    face, res = out[0]
    assert face is not None and res.outcome == KNOWN_CANDIDATE and res.best_candidate == "bob"
    assert res.quality_category in ("GOOD", "MODERATE", "POOR")  # context was attached

    out = recognize_image(image_path, FakeModel([unit(50)]), one_face(), enrollment_path=path, threshold=T)
    assert out[0][1].outcome == UNKNOWN_CANDIDATE
    assert path.read_bytes() == before  # enrollment records are preserved


def test_recognize_image_multiple_faces_each_get_a_result(image_path, tmp_path):
    path = tmp_path / "db.npz"
    save_enrollment(db(["alice", "bob"], [unit(0), unit(1)]), path)
    det = FakeDetector(np.array([[0.0, 0.0, 80.0, 80.0], [100.0, 100.0, 190.0, 190.0]]), np.array([0.95, 0.99]))
    out = recognize_image(image_path, FakeModel([unit(0), unit(40)]), det, enrollment_path=path, threshold=T)
    assert [r.outcome for _, r in out] == [KNOWN_CANDIDATE, UNKNOWN_CANDIDATE]


def test_recognize_image_bad_inputs_are_insufficient_data(image_path, tmp_path):
    path = tmp_path / "db.npz"
    save_enrollment(db(["alice"], [unit(0)]), path)
    model = FakeModel([unit(0)])
    for img, det in [
        (tmp_path / "nope.jpg", one_face()),
        (image_path, FakeDetector(None, [None])),
    ]:
        out = recognize_image(img, model, det, enrollment_path=path, threshold=T)
        assert out[0][0] is None and out[0][1].outcome == INSUFFICIENT_DATA
    out = recognize_image(image_path, model, one_face(), enrollment_path=tmp_path / "none.npz", threshold=T)
    assert out[0][1].outcome == INSUFFICIENT_DATA and "enrollment" in out[0][1].reason.lower()


def test_quality_context_failure_does_not_block_recognition(image_path, tmp_path, monkeypatch):
    path = tmp_path / "db.npz"
    save_enrollment(db(["alice"], [unit(0)]), path)
    monkeypatch.setattr(osr, "assess_image_quality", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    out = recognize_image(image_path, FakeModel([unit(0)]), one_face(), enrollment_path=path, threshold=T)
    assert out[0][1].outcome == KNOWN_CANDIDATE and out[0][1].quality_category is None


def test_module_does_not_create_or_change_the_default_enrollment_file(tmp_path, monkeypatch):
    monkeypatch.setitem(config.RECOGNITION, "enrollment_file", tmp_path / "default.npz")
    recognize_embedding(unit(0), threshold=T)  # no enrollment exists
    assert list(tmp_path.iterdir()) == []


# ============================================================ [REAL FACE]
def find_real_face_image():
    env = os.environ.get("FACE_TEST_IMAGE")
    if env and Path(env).is_file():
        return Path(env)
    for pattern in ("*.jpg", "*.jpeg", "*.png"):
        found = sorted(config.TEST_DIR.glob(pattern))
        if found:
            return found[0]
    return None


def test_real_face_pipeline_runs_end_to_end(tmp_path):
    path_img = find_real_face_image()
    if path_img is None:
        pytest.skip("No real face image. Put one in data/test/ or set FACE_TEST_IMAGE.")
    from modules.face_detection import create_detector
    from modules.face_recognition import ModelLoadError, load_model

    try:
        model = load_model(device="cpu")
    except ModelLoadError as exc:
        pytest.skip(f"Real weights unavailable: {exc}")
    det = create_detector(device="cpu")
    db_path = tmp_path / "db.npz"
    # Enrolling and querying the SAME photo only proves the plumbing works.
    assert enroll_person("person_001", path_img, model, det, db_path, allow_multiple_faces=True).ok
    face, res = recognize_image(path_img, model, det, enrollment_path=db_path, threshold=T)[0]
    assert res.outcome == KNOWN_CANDIDATE and res.best_score == pytest.approx(1.0, abs=1e-3)
