"""Tests for modules/face_recognition.py.

Test kinds:
  [MOCKED]      Fake detector and fake FaceNet. Check our code's logic only.
  [REAL MODEL]  Load the real pretrained vggface2 weights (needs them cached or
                an internet connection once). Uses synthetic input, no real face.
  [REAL FACE]   Need real weights AND a real face photo. Skipped unless one is
                found in data/test/ (.jpg/.jpeg/.png) or FACE_TEST_IMAGE is set.

All enrollment files are written to pytest's temp folders, never to data/enrollment/.
"""
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import config
from modules import face_recognition as fr
from modules.face_recognition import (
    EMBEDDING_DIM,
    EnrollmentDB,
    EnrollmentError,
    ModelLoadError,
    compare_to_enrolled,
    cosine_similarity,
    embed_crops,
    enroll_person,
    extract_embeddings,
    load_enrollment,
    normalize_embedding,
)


# ---------------------------------------------------------------- helpers
class FakeDetector:
    """Mimics MTCNN.detect() (same as in test_face_detection.py)."""

    def __init__(self, boxes=None, probs=None, points=None):
        self.boxes, self.probs, self.points = boxes, probs, points

    def detect(self, img, landmarks=False):
        return self.boxes, self.probs, self.points


class FakeModel:
    """Mimics FaceNet: returns preset 512-d vectors, one per input crop."""

    def __init__(self, vectors):
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.calls = 0

    def __call__(self, batch):
        self.calls += 1
        n = batch.shape[0]
        return torch.from_numpy(self.vectors[:n])


def one_face_detector():
    return FakeDetector(np.array([[20.0, 20.0, 120.0, 140.0]]), np.array([0.99]), None)


def two_face_detector():
    return FakeDetector(
        np.array([[0.0, 0.0, 80.0, 80.0], [100.0, 100.0, 190.0, 190.0]]),
        np.array([0.80 + 0.1, 0.99]),
        None,
    )


def unit(index):
    """A 512-d unit vector pointing along one axis (easy to reason about)."""
    v = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    v[index] = 1.0
    return v


@pytest.fixture
def image_path(tmp_path):
    p = tmp_path / "img.png"
    Image.new("RGB", (200, 200), (120, 120, 120)).save(p)
    return p


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "enroll" / "db.npz"


def find_real_face_image():
    env = os.environ.get("FACE_TEST_IMAGE")
    if env and Path(env).is_file():
        return Path(env)
    for pattern in ("*.jpg", "*.jpeg", "*.png"):
        found = sorted(config.TEST_DIR.glob(pattern))
        if found:
            return found[0]
    return None


# ============================================================ [MOCKED] math
def test_normalize_gives_unit_length():
    out = normalize_embedding(np.arange(1, EMBEDDING_DIM + 1, dtype=np.float32))
    assert out.shape == (EMBEDDING_DIM,)
    assert np.linalg.norm(out) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("bad", [np.zeros(512), np.array([]), np.full(512, np.nan)])
def test_normalize_rejects_bad_vectors(bad):
    with pytest.raises(ValueError):
        normalize_embedding(bad)


def test_cosine_similarity_known_values():
    assert cosine_similarity(unit(0), unit(0)) == pytest.approx(1.0)
    assert cosine_similarity(unit(0), unit(1)) == pytest.approx(0.0)
    assert cosine_similarity(unit(0), -unit(0)) == pytest.approx(-1.0)
    assert cosine_similarity(unit(0) * 5, unit(0) * 0.1) == pytest.approx(1.0)  # scale-free


def test_cosine_similarity_shape_mismatch():
    with pytest.raises(ValueError):
        cosine_similarity(np.ones(512), np.ones(128))


# ===================================================== [MOCKED] embeddings
def test_embed_crops_shape_and_normalization():
    vectors = np.random.default_rng(0).normal(size=(2, EMBEDDING_DIM))
    out = embed_crops(np.zeros((2, 3, 160, 160), np.float32), model=FakeModel(vectors))
    assert out.shape == (2, EMBEDDING_DIM)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)


def test_embed_crops_rejects_wrong_dimension():
    class Wrong:
        def __call__(self, batch):
            return torch.ones(batch.shape[0], 128)

    with pytest.raises(fr.RecognitionError):
        embed_crops(np.zeros((1, 3, 160, 160), np.float32), model=Wrong())


def test_extract_embeddings_one_face(image_path):
    res = extract_embeddings(image_path, model=FakeModel([unit(3)]), detector=one_face_detector())
    assert res.ok and res.embeddings.shape == (1, EMBEDDING_DIM) and len(res.faces) == 1


def test_extract_embeddings_multiple_faces(image_path):
    res = extract_embeddings(image_path, model=FakeModel([unit(0), unit(1)]), detector=two_face_detector())
    assert res.embeddings.shape == (2, EMBEDDING_DIM)


def test_extract_embeddings_no_face(image_path):
    res = extract_embeddings(image_path, model=FakeModel([unit(0)]), detector=FakeDetector(None, [None], None))
    assert not res.ok and "No face" in res.error and res.embeddings.shape == (0, EMBEDDING_DIM)


def test_extract_embeddings_missing_and_corrupt_files(tmp_path):
    model, det = FakeModel([unit(0)]), one_face_detector()
    assert "not found" in extract_embeddings(tmp_path / "nope.jpg", model, det).error
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"garbage")
    assert "Cannot read" in extract_embeddings(bad, model, det).error


def test_model_is_not_called_when_no_face(image_path):
    model = FakeModel([unit(0)])
    extract_embeddings(image_path, model=model, detector=FakeDetector(None, [None], None))
    assert model.calls == 0


# ==================================================== [MOCKED] enrollment
def test_enroll_then_load_roundtrip(image_path, db_path):
    r = enroll_person("person_A", image_path, FakeModel([unit(0)]), one_face_detector(), db_path)
    assert r.ok and r.num_embeddings_for_label == 1
    db = load_enrollment(db_path)
    assert db.labels == ["person_A"]
    assert db.embeddings.shape == (1, EMBEDDING_DIM) and db.embeddings.dtype == np.float32
    assert np.allclose(db.embeddings[0], unit(0))


def test_enroll_appends_and_counts_per_label(image_path, db_path):
    for lab, i in [("A", 0), ("B", 1), ("A", 2)]:
        r = enroll_person(lab, image_path, FakeModel([unit(i)]), one_face_detector(), db_path)
        assert r.ok
    db = load_enrollment(db_path)
    assert db.labels == ["A", "B", "A"] and db.identities == ["A", "B"]
    assert r.num_embeddings_for_label == 2


def test_enrollment_file_stores_only_expected_arrays(image_path, db_path):
    enroll_person("A", image_path, FakeModel([unit(0)]), one_face_detector(), db_path)
    with np.load(db_path, allow_pickle=False) as data:
        assert sorted(data.files) == ["embeddings", "labels", "model"]


def test_enroll_rejects_bad_labels(image_path, db_path):
    for bad in ["", "   ", None, "x" * 101]:
        r = enroll_person(bad, image_path, FakeModel([unit(0)]), one_face_detector(), db_path)
        assert not r.ok
    assert not db_path.exists()


def test_enroll_multiple_faces_rejected_by_default(image_path, db_path):
    model = FakeModel([unit(0), unit(1)])
    r = enroll_person("A", image_path, model, two_face_detector(), db_path)
    assert not r.ok and "exactly one" in r.error and not db_path.exists()


def test_enroll_multiple_faces_uses_most_confident(image_path, db_path):
    model = FakeModel([unit(0), unit(1)])  # second face has confidence 0.99
    r = enroll_person("A", image_path, model, two_face_detector(), db_path, allow_multiple_faces=True)
    assert r.ok
    assert np.allclose(load_enrollment(db_path).embeddings[0], unit(1))


def test_enroll_no_face_or_bad_image_writes_nothing(image_path, tmp_path, db_path):
    no_face = FakeDetector(None, [None], None)
    assert not enroll_person("A", image_path, FakeModel([unit(0)]), no_face, db_path).ok
    assert not enroll_person("A", tmp_path / "x.jpg", FakeModel([unit(0)]), one_face_detector(), db_path).ok
    assert not db_path.exists()


def test_enroll_does_not_overwrite_corrupt_db(image_path, db_path):
    db_path.parent.mkdir(parents=True)
    db_path.write_bytes(b"corrupt")
    r = enroll_person("A", image_path, FakeModel([unit(0)]), one_face_detector(), db_path)
    assert not r.ok and db_path.read_bytes() == b"corrupt"


def test_load_enrollment_errors(tmp_path):
    with pytest.raises(EnrollmentError):
        load_enrollment(tmp_path / "missing.npz")
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not npz")
    with pytest.raises(EnrollmentError):
        load_enrollment(bad)
    wrong = tmp_path / "wrong.npz"
    np.savez(wrong, embeddings=np.zeros((1, 10), np.float32), labels=np.array(["a"]))
    with pytest.raises(EnrollmentError):
        load_enrollment(wrong)


# ==================================================== [MOCKED] comparison
def make_db():
    emb = np.stack([unit(0), unit(1), normalize_embedding(unit(0) + unit(2))])
    return EnrollmentDB(emb, ["A", "B", "A"], "vggface2")


def test_compare_scores_and_ordering():
    res = compare_to_enrolled(unit(0), make_db(), threshold=0.5)
    assert res.ok and list(res.scores) == ["A", "B"]
    assert res.scores["A"] == pytest.approx(1.0) and res.scores["B"] == pytest.approx(0.0)
    assert res.best_label == "A" and res.best_score == pytest.approx(1.0)


def test_compare_uses_best_embedding_per_identity():
    res = compare_to_enrolled(unit(2), make_db(), threshold=None)
    assert res.scores["A"] == pytest.approx(1 / np.sqrt(2), abs=1e-6)


def test_compare_result_is_labelled_provisional():
    res = compare_to_enrolled(unit(5), make_db(), threshold=0.5)
    assert res.provisional is True and res.threshold_validated is False
    assert res.above_provisional_threshold is False  # unknown-like query: all scores 0
    assert res.best_label is not None  # still a "candidate", which is why it is provisional


def test_compare_threshold_flag_and_disable():
    assert compare_to_enrolled(unit(0), make_db(), threshold=0.9).above_provisional_threshold is True
    assert compare_to_enrolled(unit(0), make_db(), threshold=None).above_provisional_threshold is None


def test_compare_default_threshold_comes_from_config(monkeypatch):
    monkeypatch.setitem(config.RECOGNITION, "provisional_threshold", 0.123)
    assert compare_to_enrolled(unit(0), make_db()).threshold == 0.123


def test_compare_error_cases():
    assert not compare_to_enrolled(unit(0), EnrollmentDB(np.zeros((0, 512), np.float32), [])).ok
    assert not compare_to_enrolled(unit(0), None).ok
    assert not compare_to_enrolled(np.zeros(512), make_db()).ok
    assert not compare_to_enrolled(np.ones(128), make_db()).ok


def test_compare_image_with_missing_enrollment(image_path, tmp_path):
    out = fr.compare_image_to_enrolled(
        image_path, FakeModel([unit(0)]), one_face_detector(), tmp_path / "none.npz"
    )
    assert len(out) == 1 and out[0][0] is None and "No enrollment data" in out[0][1].error


def test_compare_image_end_to_end_mocked(image_path, db_path):
    enroll_person("A", image_path, FakeModel([unit(0)]), one_face_detector(), db_path)
    enroll_person("B", image_path, FakeModel([unit(1)]), one_face_detector(), db_path)
    out = fr.compare_image_to_enrolled(image_path, FakeModel([unit(1)]), one_face_detector(), db_path)
    face, res = out[0]
    assert res.ok and res.best_label == "B" and res.best_score == pytest.approx(1.0)


# ============================================================ [MOCKED] model
def test_load_model_failure_raises_model_load_error(monkeypatch):
    import facenet_pytorch

    def boom(*args, **kwargs):
        raise RuntimeError("no weights")

    monkeypatch.setattr(facenet_pytorch, "InceptionResnetV1", boom)
    with pytest.raises(ModelLoadError):
        fr.load_model()


def test_extract_embeddings_survives_model_load_failure(image_path, monkeypatch):
    monkeypatch.setattr(fr, "_default_model", None)
    monkeypatch.setattr(fr, "load_model", lambda *a, **k: (_ for _ in ()).throw(ModelLoadError("offline")))
    res = extract_embeddings(image_path, detector=one_face_detector())
    assert not res.ok and "offline" in res.error


# ========================================================== [REAL MODEL]
@pytest.fixture(scope="module")
def real_model():
    try:
        return fr.load_model(device="cpu")
    except ModelLoadError as exc:
        pytest.skip(f"Real vggface2 weights unavailable (need internet once): {exc}")


def test_real_model_outputs_exactly_512_dimensions(real_model):
    crops = np.random.default_rng(1).uniform(-1, 1, (3, 3, 160, 160)).astype(np.float32)
    out = embed_crops(crops, model=real_model)
    assert out.shape == (3, 512)
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-4)


def test_real_model_is_deterministic_in_eval_mode(real_model):
    crop = np.random.default_rng(2).uniform(-1, 1, (1, 3, 160, 160)).astype(np.float32)
    a, b = embed_crops(crop, model=real_model), embed_crops(crop, model=real_model)
    assert cosine_similarity(a[0], b[0]) == pytest.approx(1.0, abs=1e-5)


# ============================================================ [REAL FACE]
def test_real_face_embedding_and_self_similarity(real_model):
    path = find_real_face_image()
    if path is None:
        pytest.skip("No real face image. Put one in data/test/ or set FACE_TEST_IMAGE.")
    from modules.face_detection import create_detector

    res = extract_embeddings(path, model=real_model, detector=create_detector(device="cpu"))
    assert res.ok and res.embeddings.shape[1] == 512
    assert cosine_similarity(res.embeddings[0], res.embeddings[0]) == pytest.approx(1.0, abs=1e-5)
