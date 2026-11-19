"""Tests for modules/decision_engine.py.

IMPORTANT: all tests use SYNTHETIC inputs (hand-built Step 4/6/7 result objects) or
mocked models. They check that the policy logic does what it documents and that the
safety rules hold. They do NOT show that the thresholds are good, that decisions are
accurate, or anything about real biometric performance.

Test kinds:
  [SYNTHETIC]  Hand-built evidence objects.
  [SWEEP]      Exhaustive/random grids of synthetic inputs, checking safety properties.
  [MOCKED]     Fake detector/FaceNet with generated images for the pipeline glue.
  [REAL FACE]  Needs a real photo; skipped unless one is in data/test/ or FACE_TEST_IMAGE.

Files are written only to pytest temp folders.
"""
import itertools
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import config
from modules import decision_engine as de
from modules.conformal_calibration import CalibrationInput, ConformalResult, build_calibration_set
from modules.decision_engine import (
    ACCEPT,
    ACTIONS,
    CAPTURE_ANOTHER_FRAME,
    ENHANCE_AND_RETRY,
    REJECT,
    DecisionInput,
    DecisionLogger,
    DecisionPolicy,
    PolicyError,
    RetryState,
    addressable_quality_problems,
    advance_retry_state,
    decide,
    decide_for_image,
)
from modules.face_recognition import EMBEDDING_DIM, EnrollmentDB
from modules.image_quality import GOOD, MODERATE, POOR, QualityResult, assess_image_quality
from modules.open_set_recognition import (
    INSUFFICIENT_DATA,
    KNOWN_CANDIDATE,
    UNKNOWN_CANDIDATE,
    CandidateScore,
    OpenSetResult,
)


# ---------------------------------------------------------------- builders
def os_known(sim=0.8, second=0.2, label="alice", threshold=0.5):
    cands = [CandidateScore(label, sim, 1), CandidateScore("bob", second, 1)]
    return OpenSetResult(outcome=KNOWN_CANDIDATE, best_candidate=label, best_score=sim, candidates=cands,
                         threshold=threshold, reason="synthetic")


def os_unknown(sim=0.3, second=0.1, label="alice", threshold=0.5):
    cands = [CandidateScore(label, sim, 1), CandidateScore("bob", second, 1)]
    return OpenSetResult(outcome=UNKNOWN_CANDIDATE, best_candidate=label, best_score=sim, candidates=cands,
                         threshold=threshold, reason="synthetic")


def cf(p=0.01, n=99, mode="pooled"):
    return ConformalResult(p_value=p, n_calibration=n, mode=mode, sufficient=True, required_samples=19,
                           min_possible_p=1 / (n + 1))


def quality(category=GOOD, brightness=GOOD, contrast=GOOD, blur=GOOD, resolution="OK", size=112):
    return QualityResult(
        blur_score=200.0, brightness=128.0, contrast=40.0, width=size, height=size, pixel_count=size * size,
        blur_status=blur, brightness_status="OK" if brightness == GOOD else "UNDEREXPOSED", brightness_level=brightness,
        contrast_status=contrast, resolution_status=resolution, category=category,
    )


def q_good():
    return quality()


def q_dark():  # POOR, addressable by gamma
    return quality(category=POOR, brightness=POOR)


def q_blurry_moderate():  # MODERATE, addressable by sharpen
    return quality(category=MODERATE, blur=MODERATE)


def q_tiny():  # POOR, NOT addressable (resolution)
    return quality(category=POOR, resolution="TOO_SMALL", size=24)


def inp(open_set=None, conformal=None, quality_=None, **kw):
    return DecisionInput(open_set=open_set, conformal=conformal, quality=quality_, **kw)


def strong(**kw):
    return inp(os_known(), cf(0.01), q_good(), **kw)


# ============================================ [SYNTHETIC] 1. strong candidate
def test_strong_candidate_with_sufficient_evidence_is_accepted():
    res = decide(strong())
    assert res.action == ACCEPT and res.evidence_status == de.STRONG_EVIDENCE
    assert res.candidate == "alice" and res.similarity == pytest.approx(0.8) and res.p_value == pytest.approx(0.01)
    assert res.quality_category == GOOD and res.provisional is True
    assert "not proof of identity" in res.reason
    assert "not the probability that the person is genuine" in res.p_value_note
    assert any("ACCEPT criteria all met" in t for t in res.trace)


def test_moderate_quality_is_accepted_under_default_policy():
    assert decide(inp(os_known(), cf(0.01), quality(category=MODERATE, blur=MODERATE))).action == ACCEPT


def test_p_value_exactly_at_alpha_counts_as_evidence():
    assert decide(inp(os_known(), cf(config.CONFORMAL["alpha"]), q_good())).action == ACCEPT


# ======================================= [SYNTHETIC] 2. insufficient conformal evidence
def test_candidate_with_inconclusive_p_value_is_not_accepted():
    res = decide(inp(os_known(), cf(0.2), q_good()))
    assert res.action == CAPTURE_ANOTHER_FRAME and res.evidence_status == de.INCONCLUSIVE
    assert "inconclusive" in res.reason and "Needed:" in res.reason


def test_candidate_with_large_p_value_conflicts_and_is_not_accepted():
    res = decide(inp(os_known(), cf(0.9), q_good()))
    assert res.action == CAPTURE_ANOTHER_FRAME and res.evidence_status == de.CONFLICTING_EVIDENCE


def test_unsufficient_calibration_set_is_treated_as_missing_evidence():
    not_enough = ConformalResult(p_value=None, n_calibration=5, mode="quality", quality_category="POOR",
                                 sufficient=False, error="Insufficient calibration data for quality category POOR")
    res = decide(inp(os_known(), not_enough, q_good()))
    assert res.action == CAPTURE_ANOTHER_FRAME and res.evidence_status == de.INSUFFICIENT_EVIDENCE
    assert res.p_value is None


def test_conformal_result_marked_insufficient_is_not_used_even_if_it_has_a_p_value():
    odd = ConformalResult(p_value=0.01, n_calibration=5, sufficient=False)
    assert decide(inp(os_known(), odd, q_good())).action != ACCEPT


# ===================================== [SYNTHETIC] 3. poor quality + enhancement available
def test_poor_quality_with_addressable_problem_recommends_enhancement():
    res = decide(inp(os_known(0.8), cf(0.2), q_dark(), calibration_built_on_enhanced=True, evidence_from_enhanced_image=True))
    assert res.action == ENHANCE_AND_RETRY and res.reason_code == "ENHANCE_QUALITY_ADDRESSABLE"
    assert res.suggested_enhancements == ["gamma"]
    assert "may not improve recognition" in res.reason
    assert "evidence_from_enhanced_image=True" in res.recommended_next_action
    assert res.evidence_status == de.QUALITY_LIMITED


def test_original_evidence_with_an_enhanced_calibration_asks_for_comparable_evidence():
    # calibration was built on enhanced crops, so original-image evidence cannot be used as it is
    res = decide(inp(os_known(0.8), cf(0.01), q_dark(), calibration_built_on_enhanced=True))
    assert res.action == ENHANCE_AND_RETRY and res.evidence_status == de.INSUFFICIENT_EVIDENCE
    assert "not comparable" in res.reason


def test_enhancement_not_recommended_when_calibration_is_not_comparable_by_default():
    res = decide(inp(os_known(0.8), cf(0.2), q_dark()))  # calibration built on originals
    assert res.action == CAPTURE_ANOTHER_FRAME
    assert any("not built on enhanced images" in w for w in res.warnings)


def test_enhancement_allowed_when_policy_waives_the_matching_requirement():
    policy = DecisionPolicy.from_config({"require_matching_calibration_for_enhanced_evidence": False})
    assert decide(inp(os_known(0.8), cf(0.2), q_dark()), policy).action == ENHANCE_AND_RETRY


def test_moderate_blur_suggests_sharpen():
    res = decide(inp(os_known(0.8), cf(0.2), q_blurry_moderate(), calibration_built_on_enhanced=True))
    assert res.action == ENHANCE_AND_RETRY and res.suggested_enhancements == ["sharpen"]


def test_good_quality_never_gets_enhancement():
    assert decide(inp(os_known(0.8), cf(0.2), q_good(), calibration_built_on_enhanced=True)).action == CAPTURE_ANOTHER_FRAME


def test_favourable_evidence_with_poor_quality_retries_instead_of_accepting():
    res = decide(inp(os_known(), cf(0.01), q_dark(), calibration_built_on_enhanced=True, evidence_from_enhanced_image=True))
    assert res.action == ENHANCE_AND_RETRY and res.evidence_status == de.QUALITY_LIMITED


# ================================== [SYNTHETIC] 4. poor quality, no enhancement option
def test_poor_quality_with_unfixable_problem_captures_another_frame():
    res = decide(inp(os_known(0.8), cf(0.2), q_tiny(), calibration_built_on_enhanced=True))
    assert res.action == CAPTURE_ANOTHER_FRAME
    assert res.unaddressable_problems and "resolution" in res.reason
    assert res.suggested_enhancements == []


def test_enhancement_budget_used_up_falls_back_to_a_new_frame():
    res = decide(inp(os_known(0.8), cf(0.2), q_dark(), retry=RetryState(1, 0), calibration_built_on_enhanced=True))
    assert res.action == CAPTURE_ANOTHER_FRAME


def test_enhancement_disabled_in_step5_config_means_no_enhancement(monkeypatch):
    monkeypatch.setitem(config.ENHANCEMENT, "enabled_methods", ())
    res = decide(inp(os_known(0.8), cf(0.2), q_dark(), calibration_built_on_enhanced=True))
    assert res.action == CAPTURE_ANOTHER_FRAME


# ================================================ [SYNTHETIC] 5. unknown candidate
def test_unknown_candidate_with_good_quality_is_rejected_as_unknown_person_evidence():
    res = decide(inp(os_unknown(0.2), cf(0.8), q_good()))
    assert res.action == REJECT and res.evidence_status == de.UNKNOWN_PERSON_EVIDENCE
    assert res.rejected_for_unknown_person_evidence is True and res.reason_code == "REJECT_UNKNOWN_EVIDENCE"
    assert "does not prove" in res.reason and not res.retry_budget_exhausted


def test_unknown_looking_evidence_at_degraded_quality_is_not_relied_on():
    for q in (quality(category=MODERATE, blur=MODERATE), q_dark(), q_tiny()):
        res = decide(inp(os_unknown(0.2), cf(0.8), q, calibration_built_on_enhanced=False))
        assert res.action != REJECT and res.evidence_status in (de.QUALITY_LIMITED, de.INSUFFICIENT_EVIDENCE)


def test_unknown_candidate_in_grey_zone_is_inconclusive_not_rejected():
    res = decide(inp(os_unknown(0.4), cf(0.2), q_good()))
    assert res.action == CAPTURE_ANOTHER_FRAME and res.evidence_status == de.INCONCLUSIVE


def test_unknown_candidate_with_strong_conformal_evidence_conflicts():
    res = decide(inp(os_unknown(0.4), cf(0.01), q_good()))
    assert res.action == CAPTURE_ANOTHER_FRAME and res.evidence_status == de.CONFLICTING_EVIDENCE


def test_unknown_person_and_insufficient_evidence_are_distinguishable():
    unknown = decide(inp(os_unknown(0.2), cf(0.8), q_good()))
    stuck = decide(inp(os_known(0.8), cf(0.2), q_good(), retry=RetryState(1, 3)))
    assert unknown.action == stuck.action == REJECT
    assert unknown.rejected_for_unknown_person_evidence and not stuck.rejected_for_unknown_person_evidence
    assert unknown.evidence_status == de.UNKNOWN_PERSON_EVIDENCE and stuck.evidence_status == de.INSUFFICIENT_EVIDENCE
    assert "NOT an unknown-person finding" in stuck.reason


# ============================================= [SYNTHETIC] 6. missing calibration
@pytest.mark.parametrize("missing", [None, ConformalResult(error="calibration file missing")])
def test_missing_calibration_result_never_accepts_or_rejects(missing):
    for open_set in (os_known(), os_unknown(0.2)):
        res = decide(inp(open_set, missing, q_good()))
        assert res.action == CAPTURE_ANOTHER_FRAME and res.evidence_status == de.INSUFFICIENT_EVIDENCE
        assert "conformal" in res.reason.lower()


def test_missing_evidence_policy_can_fail_closed():
    policy = DecisionPolicy.from_config({"on_missing_evidence": REJECT})
    res = decide(inp(os_known(), None, q_good()), policy)
    assert res.action == REJECT and res.reason_code == "REJECT_MISSING_EVIDENCE_POLICY"
    assert not res.rejected_for_unknown_person_evidence and "not an unknown-person finding" in res.reason


def test_missing_open_set_or_insufficient_open_set():
    assert decide(inp(None, cf(), q_good())).evidence_status == de.INSUFFICIENT_EVIDENCE
    insufficient = OpenSetResult(outcome=INSUFFICIENT_DATA, reason="no embedding")
    res = decide(inp(insufficient, cf(), q_good()))
    assert res.action == CAPTURE_ANOTHER_FRAME and res.candidate is None


def test_nothing_at_all_is_handled():
    res = decide(DecisionInput())
    assert res.action == CAPTURE_ANOTHER_FRAME and res.evidence_status == de.INSUFFICIENT_EVIDENCE


# ============================================ [SYNTHETIC] 7. invalid similarity
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), 1.5, -2.0, "high", None, True])
def test_invalid_similarity_is_rejected_as_input_and_never_accepted(bad):
    o = os_known()
    o.best_score = bad
    res = decide(inp(o, cf(0.01), q_good()))
    assert res.action == CAPTURE_ANOTHER_FRAME and res.evidence_status == de.INVALID_INPUT
    assert res.similarity is None and "similarity" in res.reason


def test_tiny_float_overshoot_in_similarity_is_tolerated():
    o = os_known(1.00001)
    assert decide(inp(o, cf(0.01), q_good())).similarity == 1.0


def test_blank_or_missing_candidate_label_is_invalid():
    for label in (None, "", "  ", 5):
        o = os_known()
        o.best_candidate = label
        assert decide(inp(o, cf(0.01), q_good())).evidence_status == de.INVALID_INPUT


# ================================================== [SYNTHETIC] 8. invalid p-value
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -0.1, 1.5, "small", True])
def test_invalid_p_value_is_never_accepted(bad):
    c = cf()
    c.p_value = bad
    res = decide(inp(os_known(), c, q_good()))
    assert res.action == CAPTURE_ANOTHER_FRAME and res.evidence_status == de.INVALID_INPUT and res.p_value is None


def test_p_value_below_the_smallest_possible_is_contradictory():
    c = cf(p=0.001, n=9)  # smallest possible p is 1/10
    assert decide(inp(os_known(), c, q_good())).evidence_status == de.CONFLICTING_EVIDENCE


@pytest.mark.parametrize("n", [0, -3, None, "x", 2.5, True])
def test_invalid_calibration_count_is_invalid(n):
    c = cf()
    c.n_calibration = n
    assert decide(inp(os_known(), c, q_good())).evidence_status == de.INVALID_INPUT


# ================================================= [SYNTHETIC] 9. contradictions
def test_open_set_outcome_contradicting_its_own_score():
    low = os_known(0.4)  # KNOWN_CANDIDATE but 0.4 < its threshold 0.5
    high = os_unknown(0.7)  # UNKNOWN_CANDIDATE but 0.7 >= 0.5
    for o in (low, high):
        res = decide(inp(o, cf(0.01), q_good()))
        assert res.action == CAPTURE_ANOTHER_FRAME and res.evidence_status == de.CONFLICTING_EVIDENCE


def test_insufficient_data_with_a_candidate_is_contradictory():
    o = OpenSetResult(outcome=INSUFFICIENT_DATA, best_candidate="alice", best_score=0.9)
    assert decide(inp(o, cf(0.01), q_good())).action == CAPTURE_ANOTHER_FRAME


def test_candidate_list_inconsistent_with_best_candidate():
    o = os_known()
    o.candidates[0] = CandidateScore("mallory", 0.8, 1)
    assert decide(inp(o, cf(0.01), q_good())).evidence_status == de.CONFLICTING_EVIDENCE
    o2 = os_known()
    o2.candidates = [CandidateScore("alice", 0.8, 1), CandidateScore("bob", 0.9, 1)]  # unsorted
    assert decide(inp(o2, cf(0.01), q_good())).evidence_status == de.CONFLICTING_EVIDENCE


def test_unrecognised_outcome_and_quality_category_are_invalid():
    o = os_known()
    o.outcome = "MATCH"
    assert decide(inp(o, cf(0.01), q_good())).evidence_status == de.INVALID_INPUT
    q = q_good()
    q.category = "EXCELLENT"
    assert decide(inp(os_known(), cf(0.01), q)).evidence_status == de.INVALID_INPUT


def test_contradictory_inputs_never_produce_accept_or_reject():
    cases = [inp(os_known(0.4), cf(0.01), q_good()), inp(os_unknown(0.7), cf(0.9), q_good()),
             inp(os_known(), cf(0.9), q_good()), inp(os_unknown(0.2), cf(0.01), q_good())]
    assert all(decide(c).action == CAPTURE_ANOTHER_FRAME for c in cases)


def test_ambiguous_runner_up_blocks_accept_even_with_top_similarity():
    res = decide(inp(os_known(0.9, second=0.88), cf(0.01), q_good()))
    assert res.action == CAPTURE_ANOTHER_FRAME and res.reason_code == "CAPTURE_AMBIGUOUS_CANDIDATES"
    assert "highest similarity alone is not enough" in res.reason


def test_single_identity_gallery_has_no_margin_requirement():
    o = os_known()
    o.candidates = [CandidateScore("alice", 0.8, 3)]
    assert decide(inp(o, cf(0.01), q_good())).action == ACCEPT


def test_p_value_from_a_different_preprocessing_is_not_used():
    res = decide(inp(os_known(), cf(0.01), q_good(), evidence_from_enhanced_image=True))
    assert res.action == CAPTURE_ANOTHER_FRAME and res.reason_code == "CAPTURE_CALIBRATION_NOT_COMPARABLE"
    assert res.p_value is None
    ok = decide(inp(os_known(), cf(0.01), q_good(), evidence_from_enhanced_image=True, calibration_built_on_enhanced=True))
    assert ok.action == ACCEPT


def test_too_few_frames_blocks_accept():
    policy = DecisionPolicy.from_config({"min_frames_for_accept": 3})
    assert decide(strong(num_frames=2), policy).reason_code == "CAPTURE_MORE_FRAMES_NEEDED"
    assert decide(strong(num_frames=3), policy).action == ACCEPT


# ================================================== [SYNTHETIC] 10. retry limits
def test_retry_limit_reached_fails_closed_without_claiming_unknown_person():
    res = decide(inp(os_known(0.8), cf(0.2), q_dark(), retry=RetryState(1, 3), calibration_built_on_enhanced=True))
    assert res.action == REJECT and res.reason_code == "REJECT_RETRY_LIMIT_FAIL_CLOSED"
    assert res.retry_budget_exhausted and not res.rejected_for_unknown_person_evidence
    assert res.evidence_status == de.INSUFFICIENT_EVIDENCE


def test_retry_limit_policy_can_keep_asking_but_flags_exhaustion():
    policy = DecisionPolicy.from_config({"on_retry_exhausted": CAPTURE_ANOTHER_FRAME})
    res = decide(inp(os_known(0.8), cf(0.2), q_good(), retry=RetryState(1, 3)), policy)
    assert res.action == CAPTURE_ANOTHER_FRAME and res.retry_budget_exhausted
    assert "Stop automatic retries" in res.recommended_next_action


def test_zero_retry_limits_mean_one_attempt_only():
    policy = DecisionPolicy.from_config({"enhancement_retry_limit": 0, "frame_retry_limit": 0})
    res = decide(inp(os_known(0.8), cf(0.2), q_dark(), calibration_built_on_enhanced=True), policy)
    assert res.action == REJECT and res.retry_budget_exhausted


def test_resource_limit_blocks_retries():
    res = decide(inp(os_known(0.8), cf(0.2), q_dark(), calibration_built_on_enhanced=True, resource_allows_retry=False))
    assert res.action != ENHANCE_AND_RETRY and res.action != CAPTURE_ANOTHER_FRAME and res.retry_budget_exhausted


@pytest.mark.parametrize("bad", [RetryState(-1, 0), RetryState(0, -1), RetryState(1.5, 0), RetryState(True, 0), "x", None])
def test_invalid_retry_counters_are_safe(bad):
    res = decide(inp(os_known(), cf(0.01), q_good(), retry=bad))
    assert res.action != ACCEPT and res.evidence_status in (de.INVALID_INPUT, de.INSUFFICIENT_EVIDENCE)


def test_enhancement_is_bounded_and_the_loop_terminates():
    """Walk a never-improving poor frame through the engine with the retry-state helper."""
    state, actions = RetryState(), []
    for _ in range(50):
        res = decide(inp(os_known(0.8), cf(0.2), q_dark(), retry=state, calibration_built_on_enhanced=True,
                         evidence_from_enhanced_image=state.enhancement_retries_used > 0))
        actions.append(res.action)
        if res.action in (ACCEPT, REJECT):
            break
        state = advance_retry_state(state, res)
    pol = DecisionPolicy.from_config()
    assert actions[-1] == REJECT  # fail-closed only after everything was used
    # one enhancement attempt per frame, one initial frame plus frame_retry_limit extra frames
    assert actions.count(ENHANCE_AND_RETRY) == (pol.frame_retry_limit + 1) * pol.enhancement_retry_limit
    assert actions.count(CAPTURE_ANOTHER_FRAME) == pol.frame_retry_limit
    assert res.retry_budget_exhausted and len(actions) < 50


def test_advance_retry_state_rules():
    capture = decide(inp(os_known(0.8), cf(0.2), q_good()))
    enhance = decide(inp(os_known(0.8), cf(0.2), q_dark(), calibration_built_on_enhanced=True))
    accept = decide(strong())
    assert advance_retry_state(RetryState(1, 1), capture) == RetryState(0, 2)
    assert advance_retry_state(RetryState(0, 1), enhance) == RetryState(1, 1)
    assert advance_retry_state(RetryState(1, 1), accept) == RetryState(1, 1)


# ============================================= [SYNTHETIC] 11. missing quality info
def test_missing_quality_blocks_accept_and_reject():
    for open_set, c in ((os_known(), cf(0.01)), (os_unknown(0.2), cf(0.8))):
        res = decide(inp(open_set, c, None))
        assert res.action == CAPTURE_ANOTHER_FRAME and res.evidence_status == de.INSUFFICIENT_EVIDENCE
        assert "image-quality" in res.reason


def test_failed_quality_assessment_counts_as_missing():
    broken = QualityResult(error="Image is empty.")
    assert decide(inp(os_known(), cf(0.01), broken)).action == CAPTURE_ANOTHER_FRAME
    no_category = q_good()
    no_category.category = None
    assert decide(inp(os_known(), cf(0.01), no_category)).action == CAPTURE_ANOTHER_FRAME


# ======================================================= [SYNTHETIC] 12. logging
def fixed_clock():
    return datetime(2030, 1, 2, 3, 4, 5, tzinfo=timezone.utc)


def test_decision_is_logged_with_required_fields_and_no_personal_data(tmp_path):
    log = DecisionLogger(tmp_path / "logs" / "d.jsonl", clock=fixed_clock)
    res = decide(strong(retry=RetryState(0, 2)), decision_logger=log)
    rec = json.loads((tmp_path / "logs" / "d.jsonl").read_text(encoding="utf-8").strip())
    assert rec["action"] == ACCEPT and rec["reason"] == res.reason and rec["reason_code"] == res.reason_code
    assert rec["similarity"] == pytest.approx(0.8) and rec["p_value"] == pytest.approx(0.01)
    assert rec["quality_category"] == GOOD and rec["enhancement_retries_used"] == 0 and rec["frame_retries_used"] == 2
    assert rec["timestamp"] == "2030-01-02T03:04:05+00:00" and rec["policy_version"] == "1.0-provisional"
    assert "candidate" not in rec and "alice" not in json.dumps(rec)
    assert not any(k in rec for k in ("image", "embedding", "path", "policy", "trace"))


def test_candidate_label_is_logged_only_on_opt_in(tmp_path):
    log = DecisionLogger(tmp_path / "d.jsonl", log_candidate=True, clock=fixed_clock)
    decide(strong(), decision_logger=log)
    assert log.read_all()[0]["candidate"] == "alice"


def test_log_appends_one_line_per_decision_and_reads_back(tmp_path):
    log = DecisionLogger(tmp_path / "d.jsonl")
    for c in (strong(), inp(os_unknown(0.2), cf(0.8), q_good()), DecisionInput()):
        decide(c, decision_logger=log)
    records = log.read_all()
    assert [r["action"] for r in records] == [ACCEPT, REJECT, CAPTURE_ANOTHER_FRAME]
    assert len((tmp_path / "d.jsonl").read_text().splitlines()) == 3
    assert datetime.fromisoformat(records[0]["timestamp"]).tzinfo is not None


def test_log_reader_skips_corrupt_lines(tmp_path):
    p = tmp_path / "d.jsonl"
    log = DecisionLogger(p)
    decide(strong(), decision_logger=log)
    with open(p, "a", encoding="utf-8") as fh:
        fh.write("{broken\n")
    decide(strong(), decision_logger=log)
    assert len(log.read_all()) == 2


def test_logging_failure_never_changes_the_decision(tmp_path):
    blocked = tmp_path / "is_a_dir.jsonl"
    blocked.mkdir()
    log = DecisionLogger(blocked)
    assert log.log(decide(strong())) is False
    assert decide(strong(), decision_logger=log).action == ACCEPT


def test_default_log_location_is_local_data_folder():
    assert DecisionLogger().path == config.DECISION_LOG_FILE
    assert config.DECISION_LOG_FILE.parent == config.DATA_DIR


# ================================== [SWEEP] 13. poor quality alone never causes REJECT
def _grid():
    opens = [("known_hi", os_known(0.9)), ("known_lo", os_known(0.55)), ("unknown_lo", os_unknown(0.1)),
             ("unknown_mid", os_unknown(0.45)), ("none", None)]
    confs = [None, cf(0.01), cf(0.2), cf(0.6), cf(0.99)]
    return opens, confs


@pytest.mark.parametrize("quality_factory", [q_dark, q_tiny, q_blurry_moderate])
@pytest.mark.parametrize("enhanced_calibration", [False, True])
def test_degraded_quality_never_rejects_while_retries_remain(quality_factory, enhanced_calibration):
    opens, confs = _grid()
    for (name, o), c in itertools.product(opens, confs):
        for retry in (RetryState(0, 0), RetryState(1, 2), RetryState(1, 0)):
            res = decide(inp(o, c, quality_factory(), retry=retry, calibration_built_on_enhanced=enhanced_calibration))
            assert res.action != REJECT, (name, c and c.p_value, quality_factory.__name__, retry)
            assert res.action != ACCEPT or quality_factory is q_blurry_moderate  # POOR quality is not accepted


def test_poor_quality_rejects_only_after_every_retry_is_used_and_says_so():
    opens, confs = _grid()
    for (name, o), c in itertools.product(opens, confs):
        res = decide(inp(o, c, q_dark(), retry=RetryState(1, 3), calibration_built_on_enhanced=True))
        if res.action == REJECT:
            assert res.retry_budget_exhausted and not res.rejected_for_unknown_person_evidence
            assert res.evidence_status == de.INSUFFICIENT_EVIDENCE


def test_policy_refuses_to_allow_rejection_at_poor_quality():
    with pytest.raises(PolicyError, match="POOR"):
        DecisionPolicy.from_config({"reject_quality_categories": ("GOOD", "POOR")})


def test_unknown_person_rejection_requires_good_quality_by_default():
    for q in (q_dark(), quality(category=MODERATE, contrast=MODERATE), q_tiny()):
        assert not decide(inp(os_unknown(0.1), cf(0.9), q)).rejected_for_unknown_person_evidence


# ===================== [SWEEP] 14. the highest similarity alone never causes ACCEPT
@pytest.mark.parametrize("sim", [0.5, 0.7, 0.9, 1.0])
def test_top_similarity_alone_is_never_enough(sim):
    weak_links = [
        inp(os_known(sim), None, q_good()),                                # no conformal evidence
        inp(os_known(sim), cf(0.2), q_good()),                             # p-value not small
        inp(os_known(sim), cf(0.9), q_good()),                             # p-value says unknown-like
        inp(os_known(sim), cf(0.01), None),                                # no quality information
        inp(os_known(sim), cf(0.01), q_dark()),                            # quality too low
        inp(os_known(sim), cf(0.01), q_good(), evidence_from_enhanced_image=True),  # incomparable p-value
        inp(os_known(sim, second=sim), cf(0.01), q_good()),                # tie with runner-up
        inp(None, cf(0.01), q_good()),                                     # no open-set result
        inp(os_unknown(0.49), cf(0.01), q_good()),                         # below the match criterion
        inp(os_known(sim), ConformalResult(error="missing"), q_good()),
    ]
    for item in weak_links:
        assert decide(item).action != ACCEPT


def test_similarity_below_policy_minimum_cannot_be_accepted_even_if_open_set_said_known():
    policy = DecisionPolicy.from_config({"accept_min_similarity": 0.9})
    assert decide(inp(os_known(0.8), cf(0.01), q_good()), policy).action != ACCEPT
    assert decide(inp(os_known(0.95), cf(0.01), q_good()), policy).action == ACCEPT


def _accept_criteria_hold(i: DecisionInput, pol: DecisionPolicy) -> bool:
    """Independent restatement of the ACCEPT rule, used as an oracle in the fuzz test."""
    try:
        o, c, q = i.open_set, i.conformal, i.quality
        return bool(
            o is not None and o.outcome == KNOWN_CANDIDATE and o.best_score >= pol.accept_min_similarity
            and c is not None and c.p_value is not None and c.sufficient and c.p_value <= pol.conformal_alpha
            and q is not None and q.category in pol.accept_quality_categories
            and i.num_frames >= pol.min_frames_for_accept
            and i.evidence_from_enhanced_image == i.calibration_built_on_enhanced
            and (len(o.candidates) < 2 or o.candidates[0].score - o.candidates[1].score >= pol.accept_min_margin)
        )
    except Exception:
        return False


def test_fuzz_exactly_one_valid_action_and_accept_only_when_all_criteria_hold():
    rng = np.random.default_rng(config.CONFORMAL["random_seed"])
    pol = DecisionPolicy.from_config()
    junk = [None, float("nan"), float("inf"), -5, 5, "x", 0.0, 1.0, 0.5, 0.01, 0.3, True]
    n_accept = 0
    for _ in range(3000):
        sim = junk[rng.integers(len(junk))] if rng.random() < 0.4 else float(rng.uniform(-1, 1))
        p = junk[rng.integers(len(junk))] if rng.random() < 0.4 else float(rng.uniform(0, 1))
        o = (os_known if rng.random() < 0.5 else os_unknown)(0.5)
        o.best_score = sim
        if rng.random() < 0.7 and isinstance(sim, float) and np.isfinite(sim):
            o.candidates[0] = CandidateScore(o.best_candidate, sim, 1)
        c = cf(0.01)
        c.p_value = p
        c.n_calibration = [99, 99, 99, 0, None, 5][rng.integers(6)]
        q = [q_good, q_dark, q_tiny, q_blurry_moderate, lambda: None][rng.integers(5)]()
        item = inp([o, None][rng.random() < 0.1], [c, None][rng.random() < 0.1], q,
                   retry=RetryState(int(rng.integers(0, 3)), int(rng.integers(0, 5))),
                   num_frames=int(rng.integers(0, 3)),
                   evidence_from_enhanced_image=bool(rng.random() < 0.2),
                   calibration_built_on_enhanced=bool(rng.random() < 0.2))
        res = decide(item, pol)
        assert res.action in ACTIONS
        if res.action == ACCEPT:
            n_accept += 1
            assert _accept_criteria_hold(item, pol)
        if res.action == REJECT and res.rejected_for_unknown_person_evidence:
            assert item.open_set.outcome == UNKNOWN_CANDIDATE and item.quality.category in pol.reject_quality_categories
    assert n_accept > 0  # the sweep did exercise the ACCEPT path


# ======================================================== [SYNTHETIC] policy
def test_default_policy_values_and_snapshot_in_every_result():
    pol = DecisionPolicy.from_config()
    assert pol.conformal_alpha == config.CONFORMAL["alpha"] and pol.policy_version == "1.0-provisional"
    res = decide(strong())
    assert res.policy == pol.to_dict() and res.policy["accept_quality_categories"] == ["GOOD", "MODERATE"]
    statuses = " ".join(config.DECISION_POLICY_STATUS.values())
    assert "STATISTICAL" in statuses and "PROVISIONAL" in statuses


def test_every_policy_setting_has_a_documented_status():
    documented = set(config.DECISION_POLICY_STATUS)
    for key in config.DECISION_POLICY:
        if key != "policy_version":
            assert key in documented, key
    assert any(k.startswith("conformal_alpha") for k in documented)


@pytest.mark.parametrize(
    "bad",
    [
        {"conformal_alpha": 0}, {"conformal_alpha": 1.5}, {"reject_p_at_least": 0.01},
        {"accept_min_similarity": 2}, {"accept_min_margin": -1}, {"accept_quality_categories": ()},
        {"accept_quality_categories": ("GREAT",)}, {"enhancement_retry_limit": -1}, {"frame_retry_limit": 1.5},
        {"min_frames_for_accept": 0}, {"on_missing_evidence": "ACCEPT"}, {"on_retry_exhausted": "ENHANCE_AND_RETRY"},
        {"made_up_setting": 1}, {"require_matching_calibration_for_enhanced_evidence": "yes"},
    ],
)
def test_invalid_policies_are_refused(bad):
    with pytest.raises(PolicyError):
        DecisionPolicy.from_config(bad)


def test_policy_overrides_do_not_leak_into_config():
    before = dict(config.DECISION_POLICY)
    DecisionPolicy.from_config({"frame_retry_limit": 9})
    assert config.DECISION_POLICY == before


def test_engine_has_no_probability_of_identity_field():
    res = decide(strong())
    assert not any(hasattr(res, a) for a in ("probability", "prob_genuine", "confidence_of_identity"))


# ===================================== [SYNTHETIC] quality-to-enhancement mapping
def test_addressable_problems_follow_the_measurements():
    assert addressable_quality_problems(q_dark()) == (["gamma"], [])
    assert addressable_quality_problems(q_blurry_moderate()) == (["sharpen"], [])
    methods, unfixable = addressable_quality_problems(q_tiny())
    assert methods == [] and any("resolution" in u for u in unfixable)
    assert addressable_quality_problems(q_good()) == ([], [])
    methods, unfixable = addressable_quality_problems(quality(category=POOR, blur=POOR, size=30, resolution="TOO_SMALL"))
    assert methods == [] and len(unfixable) == 2  # small crop: blur not fixable, resolution not fixable


def test_suggestions_are_consistent_with_what_step5_actually_applies():
    from modules.image_enhancement import enhance_adaptive
    from tests.test_image_enhancement import blurred, dark, low_contrast, scene

    for make in (lambda: dark(scene()), lambda: blurred(scene()), lambda: low_contrast(scene())):
        img = make()
        q = assess_image_quality(img)
        suggested, _ = addressable_quality_problems(q)
        applied = [m for m in enhance_adaptive(img, quality=q).methods_applied if m != "denoise"]
        assert set(applied) <= set(suggested)


# ============================================================ [MOCKED] glue
class FakeDetector:
    def __init__(self, boxes=None, probs=None):
        self.boxes, self.probs = boxes, probs

    def detect(self, img, landmarks=False):
        return self.boxes, self.probs, None


class FixedModel:
    def __init__(self, vec):
        self.vec = np.asarray(vec, np.float32)

    def __call__(self, batch):
        return torch.from_numpy(np.stack([self.vec] * batch.shape[0]))


def unit(i):
    v = np.zeros(EMBEDDING_DIM, np.float32)
    v[i] = 1.0
    return v


def stranger_vec(sim, axis):
    v = np.zeros(EMBEDDING_DIM, np.float64)
    v[0], v[axis] = sim, np.sqrt(1 - sim * sim)
    return v.astype(np.float32)


@pytest.fixture
def world(tmp_path):
    gallery = EnrollmentDB(np.stack([unit(0), unit(1), unit(2)]), ["alice", "bob", "carol"], "vggface2")
    cal = build_calibration_set(
        [CalibrationInput(f"c{i}", f"stranger_{i}", stranger_vec(0.02 * i, 200 + i), "GOOD") for i in range(30)], gallery
    ).calibration_set
    rng = np.random.default_rng(0)
    img = tmp_path / "q.png"
    Image.fromarray(np.clip(rng.normal(128, 60, (160, 160, 3)), 0, 255).astype(np.uint8)).save(img)
    det = FakeDetector(np.array([[10.0, 10.0, 110.0, 110.0]]), np.array([0.99]))
    return gallery, cal, img, det


def test_pipeline_glue_accepts_a_synthetic_match_and_logs(world, tmp_path):
    gallery, cal, img, det = world
    log = DecisionLogger(tmp_path / "d.jsonl")
    out, err = decide_for_image(img, cal, gallery, FixedModel(unit(1)), det, decision_logger=log)
    assert err is None and len(out) == 1
    face, res = out[0]
    assert res.action == ACCEPT and res.candidate == "bob" and res.quality_category in (GOOD, MODERATE)
    assert log.read_all()[0]["action"] == ACCEPT


def test_pipeline_glue_rejects_a_synthetic_stranger(world):
    gallery, cal, img, det = world
    out, err = decide_for_image(img, cal, gallery, FixedModel(stranger_vec(0.05, 300)), det)
    assert err is None and out[0][1].action == REJECT and out[0][1].rejected_for_unknown_person_evidence


def test_pipeline_glue_reports_image_level_errors(world, tmp_path):
    gallery, cal, img, det = world
    assert decide_for_image(tmp_path / "missing.png", cal, gallery, FixedModel(unit(0)), det)[1] is not None
    out, err = decide_for_image(img, cal, gallery, FixedModel(unit(0)), FakeDetector(None, [None]))
    assert out == [] and "No face" in err


def test_pipeline_glue_does_not_modify_data_folders(world):
    gallery, cal, img, det = world
    before = sorted(p.name for p in config.DATA_DIR.rglob("*"))
    decide_for_image(img, cal, gallery, FixedModel(unit(0)), det)
    assert sorted(p.name for p in config.DATA_DIR.rglob("*")) == before


# =========================================================== [REAL FACE]
def test_real_face_decision_runs(world):
    path = os.environ.get("FACE_TEST_IMAGE")
    found = [Path(path)] if path and Path(path).is_file() else sorted(config.TEST_DIR.glob("*.jp*g")) + sorted(config.TEST_DIR.glob("*.png"))
    if not found:
        pytest.skip("No real face image. Put one in data/test/ or set FACE_TEST_IMAGE.")
    from modules.face_detection import create_detector
    from modules.face_recognition import ModelLoadError, load_model

    gallery, cal, _, _ = world
    try:
        model = load_model(device="cpu")
    except ModelLoadError as exc:
        pytest.skip(f"Real weights unavailable: {exc}")
    out, err = decide_for_image(found[0], cal, gallery, model, create_detector(device="cpu"))
    # The gallery and calibration are synthetic, so only the plumbing is checked, not the decision.
    assert err is None and out and out[0][1].action in ACTIONS


# ============================ [SYNTHETIC] Step 12 audit fix: separate enhanced calibration set
def test_enhancement_is_reachable_when_a_separate_enhanced_calibration_exists():
    """Before the fix, original evidence (judged on the original calibration) could never lead to
    ENHANCE_AND_RETRY under the default policy, so the proposed system's enhancement was unreachable."""
    no_flag = decide(inp(os_known(0.8), cf(0.2), q_dark()))
    assert no_flag.action == CAPTURE_ANOTHER_FRAME  # unchanged default behaviour
    with_enh_cal = decide(inp(os_known(0.8), cf(0.2), q_dark(), enhanced_calibration_available=True))
    assert with_enh_cal.action == ENHANCE_AND_RETRY and with_enh_cal.p_value == pytest.approx(0.2)
    assert not any("not built on enhanced" in w for w in with_enh_cal.warnings)


def test_enhanced_calibration_flag_never_makes_an_original_p_value_count_as_enhanced():
    res = decide(inp(os_known(), cf(0.01), q_good(), evidence_from_enhanced_image=True,
                     enhanced_calibration_available=True))  # enhanced evidence vs ORIGINAL calibration
    assert res.action != ACCEPT and res.reason_code == "CAPTURE_CALIBRATION_NOT_COMPARABLE"


def test_enhanced_calibration_flag_false_overrides_built_on_enhanced():
    res = decide(inp(os_known(0.8), cf(0.2), q_dark(), evidence_from_enhanced_image=True,
                     calibration_built_on_enhanced=True, enhanced_calibration_available=False))
    assert res.action != ENHANCE_AND_RETRY
