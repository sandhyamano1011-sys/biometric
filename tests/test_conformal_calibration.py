"""Tests for modules/conformal_calibration.py.

IMPORTANT: every test here uses SYNTHETIC scores, hand-made vectors, or mocked
models. They validate the IMPLEMENTATION (the formula, tie handling, validation,
storage, separation checks). They do NOT measure real-world statistical
performance, real error rates, or whether the exchangeability assumption holds for
any real camera or dataset.

Test kinds:
  [SYNTHETIC]  Hand-made scores/vectors.
  [SIMULATION] Random synthetic draws that are exchangeable by construction. They
               check the p-value formula, not real data.
  [MOCKED]     Fake detector/FaceNet with generated images, for the image pipeline.
  [REAL FACE]  Needs a real photo; skipped unless one is in data/test/ or
               FACE_TEST_IMAGE is set.

Files are written only to pytest temp folders, never to data/.
"""
import json
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import config
from modules import conformal_calibration as cc
from modules.conformal_calibration import (
    POOLED,
    QUALITY,
    CalibrationError,
    CalibrationInput,
    CalibrationSample,
    CalibrationSet,
    build_calibration_set,
    build_from_directory,
    conformal_p_value,
    enrollment_fingerprint,
    evaluate_image,
    load_calibration,
    max_similarity_to_gallery,
    nonconformity_from_similarity,
    required_samples,
    save_calibration,
)
from modules.face_recognition import EMBEDDING_DIM, EnrollmentDB


# ---------------------------------------------------------------- helpers
def unit(i):
    v = np.zeros(EMBEDDING_DIM, np.float32)
    v[i] = 1.0
    return v


def vec_with_similarity(sim, salt=200):
    """Unit vector whose max cosine similarity to the test gallery is exactly `sim`.

    Gallery occupies axes 0-2; `salt` picks an unused axis so vectors differ.
    """
    v = np.zeros(EMBEDDING_DIM, np.float64)
    v[0] = sim
    v[salt] = np.sqrt(max(0.0, 1.0 - sim * sim))
    return v.astype(np.float32)


@pytest.fixture
def gallery():
    return EnrollmentDB(np.stack([unit(0), unit(1), unit(2)]), ["alice", "bob", "carol"], "vggface2")


def make_set(scores_by_category, identity_prefix="stranger"):
    """CalibrationSet directly from scores (synthetic). scores_by_category: {cat or None: [scores]}."""
    samples, k = [], 0
    for cat, scores in scores_by_category.items():
        for s in scores:
            samples.append(CalibrationSample(f"s{k}", f"{identity_prefix}_{k % 7}", s, s, cat))
            k += 1
    return CalibrationSet(samples=samples, metadata={"enrollment_fingerprint": "abc"})


# ================================================ [SYNTHETIC] score calculation
def test_nonconformity_score_is_the_max_similarity():
    assert nonconformity_from_similarity(0.73) == pytest.approx(0.73)
    assert nonconformity_from_similarity(-0.2) == pytest.approx(-0.2)


def test_score_is_larger_for_faces_more_similar_to_the_gallery(gallery):
    low = nonconformity_from_similarity(max_similarity_to_gallery(vec_with_similarity(0.2), gallery))
    high = nonconformity_from_similarity(max_similarity_to_gallery(vec_with_similarity(0.8), gallery))
    assert low == pytest.approx(0.2, abs=1e-6) and high == pytest.approx(0.8, abs=1e-6) and high > low


def test_max_similarity_takes_the_best_enrolled_identity(gallery):
    q = (unit(1) * 0.9 + unit(2) * 0.3)
    assert max_similarity_to_gallery(q, gallery) == pytest.approx(0.9 / np.linalg.norm([0.9, 0.3]), abs=1e-6)


def test_float_noise_just_outside_range_is_clipped_but_real_violations_fail():
    assert nonconformity_from_similarity(1.00001) == 1.0
    for bad in (1.5, -1.5, float("nan"), float("inf"), "x", None):
        with pytest.raises(CalibrationError):
            nonconformity_from_similarity(bad)


def test_max_similarity_rejects_bad_embeddings_and_gallery(gallery):
    for bad in (np.zeros(EMBEDDING_DIM), np.full(EMBEDDING_DIM, np.nan), np.ones(10), None):
        with pytest.raises(CalibrationError):
            max_similarity_to_gallery(bad, gallery)
    with pytest.raises(CalibrationError):
        max_similarity_to_gallery(unit(0), EnrollmentDB(np.zeros((0, 512), np.float32), [], ""))


# ===================================== [SYNTHETIC] exact p-value examples
CAL = [0.1, 0.2, 0.3, 0.4, 0.5]  # n = 5


@pytest.mark.parametrize(
    "query, count_ge, expected",
    [
        (0.35, 2, Fraction(3, 6)),  # worked example in the module docstring
        (0.60, 0, Fraction(1, 6)),  # above everything: smallest possible p = 1/(n+1)
        (0.05, 5, Fraction(6, 6)),  # below everything: p = 1
        (0.30, 3, Fraction(4, 6)),  # tie with 0.3, which counts (>=)
        (0.50, 1, Fraction(2, 6)),  # tie with the maximum
        (0.10, 5, Fraction(6, 6)),  # tie with the minimum
    ],
)
def test_exact_p_values(query, count_ge, expected):
    p, n = conformal_p_value(query, CAL)
    assert n == 5
    assert p == pytest.approx(float(expected))
    assert (1 + count_ge) / 6 == pytest.approx(p)


def test_ties_use_greater_than_or_equal():
    p_tie, _ = conformal_p_value(0.3, CAL)
    p_just_above, _ = conformal_p_value(0.3 + 1e-12, CAL)
    assert p_tie == pytest.approx(4 / 6) and p_just_above == pytest.approx(3 / 6)


def test_all_equal_scores_tie_gives_p_one():
    p, n = conformal_p_value(0.4, [0.4] * 10)
    assert (p, n) == (1.0, 10)
    assert conformal_p_value(0.41, [0.4] * 10)[0] == pytest.approx(1 / 11)


def test_p_value_is_never_below_1_over_n_plus_1_nor_above_1():
    rng = np.random.default_rng(0)
    cal = rng.uniform(size=50)
    for q in (-5, 0, 0.5, 1, 5):
        p, _ = conformal_p_value(q, cal)
        assert 1 / 51 <= p <= 1.0


def test_p_value_is_monotone_in_the_query_score():
    ps = [conformal_p_value(q, CAL)[0] for q in (0.0, 0.15, 0.25, 0.35, 0.45, 0.9)]
    assert ps == sorted(ps, reverse=True)


def test_calibration_order_does_not_matter():
    shuffled = [0.4, 0.1, 0.5, 0.3, 0.2]
    assert conformal_p_value(0.35, shuffled) == conformal_p_value(0.35, CAL)


# ======================================== [SYNTHETIC] empty / invalid input
def test_empty_calibration_raises():
    for empty in ([], np.array([])):
        with pytest.raises(CalibrationError, match="empty"):
            conformal_p_value(0.5, empty)


def test_too_few_samples_raises():
    with pytest.raises(CalibrationError, match="at least"):
        conformal_p_value(0.5, [0.1, 0.2], min_samples=3)


@pytest.mark.parametrize(
    "bad_cal", [[0.1, float("nan")], [0.1, float("inf")], ["a", "b"], [[0.1, 0.2], [0.3, 0.4]], None]
)
def test_invalid_calibration_scores_raise(bad_cal):
    with pytest.raises(CalibrationError):
        conformal_p_value(0.5, bad_cal)


@pytest.mark.parametrize("bad_q", [float("nan"), float("inf"), "x", None])
def test_invalid_query_score_raises(bad_q):
    with pytest.raises(CalibrationError):
        conformal_p_value(bad_q, CAL)


def test_evaluate_on_empty_set_returns_error_result_not_exception():
    res = CalibrationSet(metadata={"enrollment_fingerprint": "x"}).evaluate_score(0.5)
    assert not res.ok and res.p_value is None and "Insufficient" in res.error


# ======================================== [SYNTHETIC] required sample counts
@pytest.mark.parametrize("alpha, n", [(0.05, 19), (0.1, 9), (0.01, 99), (0.2, 4)])
def test_required_samples_from_alpha(alpha, n, monkeypatch):
    monkeypatch.setitem(config.CONFORMAL, "min_calibration_samples", None)
    assert required_samples(alpha) == n
    # with exactly n samples the smallest possible p equals alpha
    assert 1 / (n + 1) == pytest.approx(alpha)


def test_required_samples_override_and_validation(monkeypatch):
    monkeypatch.setitem(config.CONFORMAL, "min_calibration_samples", None)
    assert required_samples(0.05, override=7) == 7
    monkeypatch.setitem(config.CONFORMAL, "min_calibration_samples", 12)
    assert required_samples(0.05) == 12
    monkeypatch.setitem(config.CONFORMAL, "min_calibration_samples", None)
    for bad in (0, 1, -0.1, 2):
        with pytest.raises(CalibrationError):
            required_samples(bad)
    with pytest.raises(CalibrationError):
        required_samples(override=0)


# ================================== [SYNTHETIC] pooled vs quality-conditioned
@pytest.fixture
def mixed_set():
    rng = np.random.default_rng(1)
    return make_set(
        {
            "GOOD": list(rng.uniform(0.0, 0.3, 40)),
            "MODERATE": list(rng.uniform(0.1, 0.5, 40)),
            "POOR": list(rng.uniform(0.2, 0.8, 5)),  # too few for alpha = 0.05
            None: list(rng.uniform(0.0, 0.5, 10)),
        }
    )


def test_pooled_uses_every_sample(mixed_set):
    res = mixed_set.evaluate_score(0.4, POOLED)
    assert res.ok and res.n_calibration == 95 and res.mode == POOLED and res.quality_category is None
    assert res.p_value == pytest.approx(conformal_p_value(0.4, mixed_set.scores())[0])


def test_quality_mode_uses_only_that_category(mixed_set):
    good = mixed_set.evaluate_score(0.4, QUALITY, "GOOD")
    mod = mixed_set.evaluate_score(0.4, QUALITY, "MODERATE")
    assert good.n_calibration == 40 and mod.n_calibration == 40
    assert good.p_value == pytest.approx(conformal_p_value(0.4, mixed_set.scores("GOOD"))[0])
    assert good.p_value < mod.p_value  # same score, different calibration populations


def test_categories_are_counted_separately(mixed_set):
    assert mixed_set.counts_by_category() == {"GOOD": 40, "MODERATE": 40, "POOR": 5, "UNKNOWN": 10}


def test_insufficient_quality_set_gives_no_p_value_and_no_fallback(mixed_set):
    res = mixed_set.evaluate_score(0.4, QUALITY, "POOR")
    assert not res.ok and res.p_value is None and not res.sufficient
    assert res.n_calibration == 5 and res.required_samples == 19
    assert "POOR" in res.error and "No p-value" in res.error and "no other category" in res.error
    pooled = mixed_set.evaluate_score(0.4, POOLED)
    assert pooled.ok  # the pooled value exists, but it was NOT substituted for POOR
    assert res.p_value is None


def test_quality_mode_requires_a_valid_category_and_never_guesses(mixed_set):
    for bad in (None, "EXCELLENT", "good"):
        res = mixed_set.evaluate_score(0.4, QUALITY, bad)
        assert res.p_value is None and "No fallback" in res.error
    assert mixed_set.evaluate_score(0.4, "weird").p_value is None


def test_samples_without_a_category_only_count_in_pooled(mixed_set):
    assert mixed_set.scores("GOOD").size == 40
    assert mixed_set.scores().size == 95  # includes the 10 uncategorised samples


def test_evaluate_both_reports_pooled_and_quality_side_by_side(mixed_set):
    both = mixed_set.evaluate_both(0.4, "GOOD")
    assert set(both) == {POOLED, QUALITY} and both[POOLED].ok and both[QUALITY].ok
    assert both[POOLED].p_value != both[QUALITY].p_value
    poor = mixed_set.evaluate_both(0.4, "POOR")
    assert poor[POOLED].ok and not poor[QUALITY].ok


def test_result_always_carries_the_interpretation_caveat(mixed_set):
    for res in (mixed_set.evaluate_score(0.4), mixed_set.evaluate_score(0.4, QUALITY, "POOR")):
        assert "not the probability that a person is genuine" in res.note
    assert not hasattr(mixed_set.evaluate_score(0.4), "accepted")  # no accept/reject here


def test_score_can_be_marked_with_min_possible_p(mixed_set):
    res = mixed_set.evaluate_score(0.99, POOLED)
    assert res.p_value == pytest.approx(1 / 96) == pytest.approx(res.min_possible_p)


# ======================= [SYNTHETIC] orientation: small p = more like the gallery
def test_matching_query_gets_small_p_and_stranger_like_query_gets_large_p(gallery):
    inputs = [
        CalibrationInput(f"c{i}", f"stranger_{i}", vec_with_similarity(0.05 + 0.02 * i, 200 + i))
        for i in range(30)
    ]  # strangers have max similarity 0.05 .. 0.63
    cal = build_calibration_set(inputs, gallery).calibration_set
    same_person = cal.evaluate_embedding(unit(1), gallery)  # similarity 1.0
    stranger_like = cal.evaluate_embedding(vec_with_similarity(0.1, 300), gallery)
    assert same_person.p_value == pytest.approx(1 / 31)
    assert stranger_like.p_value > 0.8
    assert same_person.query_max_similarity == pytest.approx(1.0, abs=1e-6)


# ============================================== [SIMULATION] formula validity
def test_p_value_is_super_uniform_for_exchangeable_synthetic_draws():
    """For exchangeable continuous scores, P(p <= k/(n+1)) = k/(n+1). Checks the formula only."""
    rng = np.random.default_rng(config.CONFORMAL["random_seed"])
    n, trials = 99, 20000
    cal_all = rng.normal(size=(trials, n))
    queries = rng.normal(size=trials)
    p = (1 + (cal_all >= queries[:, None]).sum(axis=1)) / (n + 1)
    for alpha in (0.05, 0.1, 0.25, 0.5):
        assert (p <= alpha).mean() <= alpha + 0.01
        assert (p <= alpha).mean() >= alpha - 0.02  # and it is not wildly conservative
    assert set(np.unique(p)) <= {k / (n + 1) for k in range(1, n + 2)}  # only multiples of 1/(n+1)


def test_simulation_is_reproducible_with_a_fixed_seed():
    def run():
        rng = np.random.default_rng(config.CONFORMAL["random_seed"])
        return conformal_p_value(rng.normal(), rng.normal(size=50))[0]

    assert run() == run()


# ============================== [SYNTHETIC] building and identity separation
def test_build_scores_each_sample_against_the_gallery(gallery):
    inputs = [CalibrationInput(f"c{i}", f"stranger_{i}", vec_with_similarity(s, 200 + i), cat)
              for i, (s, cat) in enumerate([(0.2, "GOOD"), (0.5, "POOR"), (0.7, None)])]
    report = build_calibration_set(inputs, gallery)
    cal = report.calibration_set
    assert [round(s.max_similarity, 5) for s in cal.samples] == [0.2, 0.5, 0.7]
    assert [s.nonconformity_score for s in cal.samples] == [s.max_similarity for s in cal.samples]
    assert [s.quality_category for s in cal.samples] == ["GOOD", "POOR", None]
    assert report.skipped == []
    m = cal.metadata
    assert m["num_enrolled_identities"] == 3 and m["embedding_model"] == "vggface2"
    assert m["preprocessing"] == "original face crops, no enhancement"
    assert m["quality_thresholds"] == dict(config.QUALITY)


def test_enrolled_identities_are_never_used_for_calibration(gallery):
    inputs = [
        CalibrationInput("a", "alice", unit(5)),
        CalibrationInput("b", "  BOB ", unit(6)),  # same person, different case/spacing
        CalibrationInput("c", "stranger_1", vec_with_similarity(0.3)),
    ]
    report = build_calibration_set(inputs, gallery)
    assert [s.identity for s in report.calibration_set.samples] == ["stranger_1"]
    assert {sid for sid, _ in report.skipped} == {"a", "b"}
    assert all("enrolled" in why for _, why in report.skipped)


def test_calibration_identities_can_be_checked_against_test_identities(gallery):
    cal = build_calibration_set(
        [CalibrationInput(f"c{i}", f"stranger_{i}", vec_with_similarity(0.3, 200 + i)) for i in range(3)], gallery
    ).calibration_set
    assert cal.check_disjoint(["test_a", "test_b"]) == []
    assert cal.check_disjoint(["test_a", "Stranger_1"]) == ["Stranger_1"]
    assert set(cal.identities).isdisjoint({"alice", "bob", "carol"})


def test_bad_samples_are_skipped_and_reported_not_repaired(gallery):
    nan_vec = unit(7)
    nan_vec[3] = np.nan
    inputs = [
        CalibrationInput("ok", "s1", vec_with_similarity(0.3)),
        CalibrationInput("ok", "s2", vec_with_similarity(0.4)),  # duplicate id
        CalibrationInput("nan", "s3", nan_vec),
        CalibrationInput("zero", "s4", np.zeros(EMBEDDING_DIM)),
        CalibrationInput("dim", "s5", np.ones(10)),
        CalibrationInput("cat", "s6", vec_with_similarity(0.3), "EXCELLENT"),
        CalibrationInput("blank", "  ", vec_with_similarity(0.3)),
    ]
    report = build_calibration_set(inputs, gallery)
    assert [s.sample_id for s in report.calibration_set.samples] == ["ok"]
    assert {sid for sid, _ in report.skipped} == {"nan", "zero", "dim", "cat", "blank"} | {"ok"}
    assert len(report.skipped) == 6


def test_unusable_gallery_raises():
    with pytest.raises(CalibrationError):
        build_calibration_set([CalibrationInput("a", "s", unit(5))], EnrollmentDB(np.zeros((0, 512), np.float32), [], ""))


def test_warnings_about_correlated_samples(gallery):
    one_person = [CalibrationInput(f"c{i}", "stranger_1", vec_with_similarity(0.3, 200 + i)) for i in range(4)]
    warnings = " ".join(build_calibration_set(one_person, gallery).warnings)
    assert "one identity" in warnings and "correlated" in warnings
    assert build_calibration_set(one_person, gallery).calibration_set.identity_counts == {"stranger_1": 4}


def test_no_samples_produces_empty_set_with_warning(gallery):
    report = build_calibration_set([], gallery)
    assert len(report.calibration_set) == 0 and any("No valid" in w for w in report.warnings)


# =============================================== [SYNTHETIC] fingerprints
def test_fingerprint_is_stable_and_detects_gallery_changes(gallery):
    assert enrollment_fingerprint(gallery) == enrollment_fingerprint(gallery)
    changed = EnrollmentDB(np.stack([unit(0), unit(1), unit(3)]), ["alice", "bob", "carol"], "vggface2")
    relabeled = EnrollmentDB(gallery.embeddings, ["alice", "bob", "dave"], "vggface2")
    other_model = EnrollmentDB(gallery.embeddings, gallery.labels, "casia-webface")
    assert len({enrollment_fingerprint(x) for x in (gallery, changed, relabeled, other_model)}) == 4


def test_evaluating_against_a_changed_gallery_is_refused(gallery):
    cal = build_calibration_set(
        [CalibrationInput(f"c{i}", f"s{i}", vec_with_similarity(0.3, 200 + i)) for i in range(20)], gallery
    ).calibration_set
    assert cal.evaluate_embedding(unit(0), gallery).ok
    bigger = EnrollmentDB(np.stack([unit(0), unit(1), unit(2), unit(9)]), ["alice", "bob", "carol", "dave"], "vggface2")
    res = cal.evaluate_embedding(unit(0), bigger)
    assert not res.ok and "gallery has changed" in res.error


def test_evaluate_embedding_returns_errors_for_bad_queries(gallery):
    cal = build_calibration_set(
        [CalibrationInput(f"c{i}", f"s{i}", vec_with_similarity(0.3, 200 + i)) for i in range(20)], gallery
    ).calibration_set
    for bad in (np.zeros(EMBEDDING_DIM), np.ones(3), None):
        res = cal.evaluate_embedding(bad, gallery)
        assert not res.ok and res.p_value is None


# =================================================== [SYNTHETIC] storage
@pytest.fixture
def stored(gallery, tmp_path):
    inputs = [
        CalibrationInput(f"c{i}", f"stranger_{i % 5}", vec_with_similarity(0.02 * i, 200 + i), ["GOOD", "POOR", None][i % 3])
        for i in range(30)
    ]
    cal = build_calibration_set(inputs, gallery).calibration_set
    path = save_calibration(cal, tmp_path / "cal" / "scores.json")
    return cal, path


def test_save_load_roundtrip_is_exact(stored):
    cal, path = stored
    loaded = load_calibration(path)
    assert loaded.samples == cal.samples
    assert loaded.metadata == json.loads(json.dumps(cal.metadata))
    assert loaded.evaluate_score(0.33).p_value == cal.evaluate_score(0.33).p_value


def test_saved_file_contains_no_images_embeddings_or_paths(stored):
    _, path = stored
    text = path.read_text(encoding="utf-8")
    payload = json.loads(text)
    assert set(payload) == {"schema_version", "score_definition", "metadata", "samples"}
    assert set(payload["samples"][0]) == {"sample_id", "identity", "max_similarity", "nonconformity_score", "quality_category"}
    assert "embedding\"" not in text and "C:\\" not in text and "path" not in text.lower().replace("preprocessing", "")
    assert not list(path.parent.glob("*.tmp"))  # atomic write left no temp file


def test_saving_an_empty_set_is_refused(tmp_path):
    with pytest.raises(CalibrationError):
        save_calibration(CalibrationSet(metadata={"enrollment_fingerprint": "x"}), tmp_path / "x.json")
    assert not (tmp_path / "x.json").exists()


def test_missing_calibration_file(tmp_path):
    with pytest.raises(CalibrationError, match="No calibration file"):
        load_calibration(tmp_path / "none.json")


def _edit(path, fn):
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d.update(schema_version=99),
        lambda d: d.update(score_definition="1 - similarity"),
        lambda d: d.pop("samples"),
        lambda d: d.update(samples=[]),
        lambda d: d["metadata"].pop("enrollment_fingerprint"),
        lambda d: d.update(metadata="nope"),
        lambda d: d["samples"][0].update(nonconformity_score=0.123456),  # != max_similarity
        lambda d: d["samples"][0].update(nonconformity_score=float("nan"), max_similarity=float("nan")),
        lambda d: d["samples"][0].update(max_similarity=5.0, nonconformity_score=5.0),
        lambda d: d["samples"][0].update(max_similarity="high"),
        lambda d: d["samples"][0].update(quality_category="EXCELLENT"),
        lambda d: d["samples"][0].update(identity=" "),
        lambda d: d["samples"][1].update(sample_id=d["samples"][0]["sample_id"]),
        lambda d: d["samples"][0].pop("identity"),
        lambda d: d["samples"].__setitem__(0, "not a record"),
    ],
)
def test_corrupted_but_parseable_files_are_rejected(stored, mutation):
    _, path = stored
    _edit(path, mutation)
    with pytest.raises(CalibrationError):
        load_calibration(path)


@pytest.mark.parametrize("content", [b"", b"not json", b"[1, 2, 3]", b"null", b'{"schema_version": 1'])
def test_garbage_files_are_rejected(tmp_path, content):
    bad = tmp_path / "bad.json"
    bad.write_bytes(content)
    with pytest.raises(CalibrationError):
        load_calibration(bad)


# ================================================= [SYNTHETIC] reproducibility
def test_building_twice_gives_identical_results_and_files(gallery, tmp_path):
    def build():
        return build_calibration_set(
            [CalibrationInput(f"c{i}", f"s{i % 4}", vec_with_similarity(0.015 * i, 200 + i), "GOOD") for i in range(40)],
            gallery,
        ).calibration_set

    a, b = build(), build()
    pa, pb = save_calibration(a, tmp_path / "a.json"), save_calibration(b, tmp_path / "b.json")
    assert pa.read_bytes() == pb.read_bytes()
    assert a.evaluate_score(0.4).p_value == b.evaluate_score(0.4).p_value


# ======================================================== [MOCKED] pipeline
class FakeDetector:
    def __init__(self, boxes=None, probs=None):
        self.boxes, self.probs = boxes, probs

    def detect(self, img, landmarks=False):
        return self.boxes, self.probs, None


class SequenceModel:
    """Returns the next preset vector on every call (one face per call)."""

    def __init__(self, vectors):
        self.vectors, self.i = list(vectors), 0

    def __call__(self, batch):
        out = np.stack([self.vectors[(self.i + k) % len(self.vectors)] for k in range(batch.shape[0])])
        self.i += batch.shape[0]
        return torch.from_numpy(out.astype(np.float32))


def one_face():
    return FakeDetector(np.array([[10.0, 10.0, 90.0, 90.0]]), np.array([0.99]))


def make_image(path):
    rng = np.random.default_rng(0)
    Image.fromarray(np.clip(rng.normal(128, 60, (120, 120, 3)), 0, 255).astype(np.uint8)).save(path)


def test_build_from_directory_uses_folder_names_as_identities(gallery, tmp_path):
    root = tmp_path / "calib"
    for person, count in [("person_a", 2), ("person_b", 1), ("alice", 1)]:  # alice IS enrolled
        (root / person).mkdir(parents=True)
        for k in range(count):
            make_image(root / person / f"img{k}.png")
    (root / "person_a" / "notes.txt").write_text("not an image")
    # folders are visited alphabetically: alice, person_a, person_b
    model = SequenceModel([unit(4), vec_with_similarity(0.2, 200), vec_with_similarity(0.4, 201), vec_with_similarity(0.6, 202)])

    report = build_from_directory(root, gallery, model, one_face())
    cal = report.calibration_set
    assert [(s.sample_id, s.identity) for s in cal.samples] == [
        ("person_a_0001", "person_a"), ("person_a_0002", "person_a"), ("person_b_0001", "person_b"),
    ]
    assert [round(s.max_similarity, 3) for s in cal.samples] == [0.2, 0.4, 0.6]
    assert all(s.quality_category in ("GOOD", "MODERATE", "POOR") for s in cal.samples)
    assert [sid for sid, _ in report.skipped] == ["alice_0001"]
    assert "enrolled" in report.skipped[0][1]
    assert not set(cal.identities) & set(gallery.labels)  # calibration and gallery stay separate


def test_build_from_directory_skips_images_without_exactly_one_face(gallery, tmp_path):
    root = tmp_path / "calib"
    (root / "p1").mkdir(parents=True)
    make_image(root / "p1" / "a.png")
    (root / "p1" / "corrupt.png").write_bytes(b"junk")
    report = build_from_directory(root, gallery, SequenceModel([vec_with_similarity(0.3)]),
                                  FakeDetector(None, [None]))
    assert len(report.calibration_set) == 0 and len(report.skipped) == 2
    two = FakeDetector(np.array([[0.0, 0.0, 50.0, 50.0], [60.0, 60.0, 110.0, 110.0]]), np.array([0.99, 0.99]))
    report = build_from_directory(root, gallery, SequenceModel([unit(300), unit(301)]), two)
    assert any("2 faces" in why for _, why in report.skipped)


def test_build_from_directory_missing_folder(gallery, tmp_path):
    with pytest.raises(CalibrationError, match="not found"):
        build_from_directory(tmp_path / "nope", gallery)


def test_build_from_directory_never_writes_into_calibration_or_data_folders(gallery, tmp_path):
    root = tmp_path / "calib"
    (root / "p1").mkdir(parents=True)
    make_image(root / "p1" / "a.png")
    before = sorted(p.name for p in root.rglob("*"))
    build_from_directory(root, gallery, SequenceModel([vec_with_similarity(0.3)]), one_face())
    assert sorted(p.name for p in root.rglob("*")) == before


def test_evaluate_image_end_to_end(gallery, tmp_path):
    inputs = [CalibrationInput(f"c{i}", f"s{i}", vec_with_similarity(0.03 * i, 200 + i), "GOOD") for i in range(25)]
    cal = build_calibration_set(inputs, gallery).calibration_set
    img = tmp_path / "q.png"
    make_image(img)
    faces, err = evaluate_image(img, cal, gallery, SequenceModel([unit(1)]), one_face(), modes=(POOLED, QUALITY))
    assert err is None and len(faces) == 1
    face, category, results = faces[0]
    assert results[POOLED].ok and results[POOLED].p_value == pytest.approx(1 / 26)
    assert category in ("GOOD", "MODERATE", "POOR")
    assert set(results) == {POOLED, QUALITY}


def test_evaluate_image_bad_inputs(gallery, tmp_path):
    cal = build_calibration_set(
        [CalibrationInput(f"c{i}", f"s{i}", vec_with_similarity(0.3, 200 + i)) for i in range(20)], gallery
    ).calibration_set
    faces, err = evaluate_image(tmp_path / "missing.png", cal, gallery, SequenceModel([unit(1)]), one_face())
    assert faces == [] and "not found" in err
    img = tmp_path / "q.png"
    make_image(img)
    faces, err = evaluate_image(img, cal, gallery, SequenceModel([unit(1)]), FakeDetector(None, [None]))
    assert faces == [] and "No face" in err


# ======================================================= [REAL FACE]
def test_real_face_image_gets_a_p_value_object(gallery):
    path = os.environ.get("FACE_TEST_IMAGE")
    candidates = [Path(path)] if path and Path(path).is_file() else sorted(config.TEST_DIR.glob("*.jp*g")) + sorted(config.TEST_DIR.glob("*.png"))
    if not candidates:
        pytest.skip("No real face image. Put one in data/test/ or set FACE_TEST_IMAGE.")
    from modules.face_detection import create_detector
    from modules.face_recognition import ModelLoadError, load_model

    try:
        model = load_model(device="cpu")
    except ModelLoadError as exc:
        pytest.skip(f"Real weights unavailable: {exc}")
    cal = build_calibration_set(
        [CalibrationInput(f"c{i}", f"s{i}", vec_with_similarity(0.03 * i, 200 + i), "GOOD") for i in range(25)], gallery
    ).calibration_set
    faces, err = evaluate_image(candidates[0], cal, gallery, model, create_detector(device="cpu"))
    # Only the plumbing is checked: the gallery here is synthetic, so the p-value means nothing.
    assert err is None and faces
