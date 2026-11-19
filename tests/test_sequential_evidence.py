"""Tests for modules/sequential_evidence.py.

IMPORTANT: every test uses SYNTHETIC per-frame results (hand-built Step 4/6/7 objects)
or mocked models. They check that the session logic, the aggregation rules and the
safeguards behave as documented. They do NOT establish statistical validity, the
behaviour of real video frames, or real-world biometric accuracy. In particular they
make no claim about sequential error rates: none is claimed by the module either.

Test kinds:
  [SYNTHETIC]  Hand-built frame evidence.
  [SWEEP]      Random sequences checking safety properties.
  [MOCKED]     Fake detector/FaceNet with generated images for the pipeline glue.
  [REAL FACE]  Needs real photos; skipped unless one is in data/test/ or FACE_TEST_IMAGE.

Files are written only to pytest temp folders.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import config
from modules import sequential_evidence as se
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
    RetryState,
    decide,
)
from modules.face_recognition import EMBEDDING_DIM, EnrollmentDB
from modules.open_set_recognition import INSUFFICIENT_DATA, OpenSetResult
from modules.sequential_evidence import (
    CORRELATION_CAUTION,
    NO_MATCH,
    AggregatedEvidence,
    FrameInput,
    SequentialEvidenceManager,
    SequentialLogger,
    SequentialSettings,
    SettingsError,
    WeakestLinkAggregator,
    candidate_consistency,
    frames_from_images,
    similarity_slope,
)
from tests.test_decision_engine import cf, os_known, os_unknown, q_dark, q_good, q_tiny, quality


# ---------------------------------------------------------------- builders
def known(label="alice", sim=0.8, p=0.01, q=None, **kw):
    return FrameInput(os_known(sim, label=label), cf(p) if p is not None else None, q or q_good(), **kw)


def unknown(sim=0.2, p=0.8, q=None, **kw):
    return FrameInput(os_unknown(sim), cf(p), q or q_good(), **kw)


def manager(**overrides):
    settings = overrides.pop("settings", None)
    if settings is None:
        settings = SequentialSettings.from_config(overrides.pop("setting_overrides", None))
    return SequentialEvidenceManager(settings=settings, **overrides)


def feed(mgr, frames):
    outcomes = []
    for f in frames:
        outcomes.append(mgr.add_frame(f))
        if outcomes[-1].finished:
            break
    return outcomes


# ======================================================== [SYNTHETIC] 1. one valid frame
def test_one_strong_frame_is_not_enough_to_accept():
    m = manager()
    out = m.add_frame(known(sim=1.0, p=0.01))
    assert out.decision.action == CAPTURE_ANOTHER_FRAME and not out.finished
    assert out.decision.reason_code == "CAPTURE_MORE_FRAMES_NEEDED"
    assert m.frames_processed == 1 and len(m.history) == 1 and m.history[0].usable


def test_one_frame_accepts_only_if_the_settings_allow_it():
    m = manager(setting_overrides={"min_valid_frames": 1, "aggregation_window": 1})
    out = m.add_frame(known())
    assert out.decision.action == ACCEPT and out.finished and out.stop_reason == se.STOP_TERMINAL


def test_one_unknown_looking_frame_does_not_reject():
    out = manager().add_frame(unknown())
    assert out.decision.action == CAPTURE_ANOTHER_FRAME and not out.finished
    assert out.decision.reason_code == "CAPTURE_MORE_VALID_FRAMES_NEEDED"
    assert not out.decision.rejected_for_unknown_person_evidence


# ========================================== [SYNTHETIC] 2. consistent candidate frames
def test_two_consistent_strong_frames_accept_and_stop():
    m = manager()
    outs = feed(m, [known(), known(), known()])
    assert len(outs) == 2 and outs[-1].decision.action == ACCEPT and outs[-1].finished
    assert outs[-1].stop_reason == se.STOP_TERMINAL and m.frames_processed == 2
    assert outs[-1].decision.candidate == "alice" and outs[-1].aggregated.consistency == 1.0
    assert outs[-1].aggregated.support_frame_indices == [0, 1]


def test_two_consistent_unknown_frames_reject_as_unknown_person_evidence():
    outs = feed(manager(), [unknown(), unknown()])
    d = outs[-1].decision
    assert d.action == REJECT and d.rejected_for_unknown_person_evidence and outs[-1].finished


def test_consistent_frames_with_weak_evidence_keep_asking():
    outs = feed(manager(), [known(p=0.2)] * 3)
    assert [o.decision.action for o in outs] == [CAPTURE_ANOTHER_FRAME] * 3 and not outs[-1].finished


# ================================================= [SYNTHETIC] 3. conflicting candidates
def test_conflicting_candidates_never_accept_and_ask_for_more():
    m = manager()
    outs = feed(m, [known("alice"), known("bob")])
    d = outs[-1].decision
    assert d.action == CAPTURE_ANOTHER_FRAME and d.reason_code == "CAPTURE_FRAMES_DISAGREE"
    assert d.evidence_status == "CONFLICTING_EVIDENCE" and outs[-1].aggregated.claim_type == "MIXED"
    assert not outs[-1].finished


def test_session_recovers_once_a_single_candidate_dominates_the_window():
    m = manager()
    outs = feed(m, [known("alice"), known("bob"), known("bob"), known("bob")])
    assert [o.decision.action for o in outs] == [CAPTURE_ANOTHER_FRAME] * 3 + [ACCEPT]
    assert outs[-1].decision.candidate == "bob" and outs[-1].aggregated.window_frame_indices == [1, 2, 3]


def test_match_versus_no_match_frames_disagree():
    outs = feed(manager(), [known(), unknown()])
    assert outs[-1].decision.action == CAPTURE_ANOTHER_FRAME and outs[-1].aggregated.claim_type == "MIXED"
    outs = feed(manager(), [unknown(), known()])
    assert outs[-1].decision.action == CAPTURE_ANOTHER_FRAME


def test_lower_consistency_requirement_uses_only_the_agreeing_frames():
    m = manager(setting_overrides={"min_candidate_consistency": 0.66})
    outs = feed(m, [known("bob"), known("alice"), known("bob")])
    last = outs[-1]
    assert last.aggregated.consistent and last.aggregated.consistency == pytest.approx(2 / 3)
    assert last.aggregated.support_frame_indices == [0, 2] and last.decision.action == ACCEPT


def test_mixed_preprocessing_in_the_window_is_treated_as_disagreement():
    a = known(evidence_from_enhanced_image=False)
    b = known(evidence_from_enhanced_image=True, calibration_built_on_enhanced=True)
    out = feed(manager(), [a, b])[-1]
    assert out.decision.action != ACCEPT and out.aggregated.claim_type == "MIXED"
    assert any("preprocessing" in n for n in out.aggregated.notes)


# ==================================================== [SYNTHETIC] 4. invalid frame input
@pytest.mark.parametrize(
    "bad",
    [
        None, "not a frame", 42, {"open_set": 1}, FrameInput(),
        FrameInput(error="no face detected"),
        FrameInput(open_set=OpenSetResult(outcome=INSUFFICIENT_DATA, reason="no embedding")),
        FrameInput(open_set=OpenSetResult(outcome="MATCH", best_candidate="a", best_score=0.9), conformal=cf(), quality=q_good()),
    ],
)
def test_invalid_frames_are_recorded_and_never_crash(bad):
    m = manager()
    out = m.add_frame(bad)
    rec = out.record
    assert rec is not None and not rec.usable and rec.invalid_reason
    assert out.decision.action in ACTIONS and out.decision.action != ACCEPT
    assert m.frames_processed == 1  # an invalid frame still uses frame budget


def test_non_finite_similarity_makes_the_frame_unusable():
    o = os_known()
    o.best_score = float("nan")
    out = manager().add_frame(FrameInput(o, cf(), q_good()))
    assert not out.record.usable and "rejected by the engine" in out.record.invalid_reason


def test_invalid_frames_are_skipped_not_used_as_evidence():
    m = manager()
    outs = feed(m, [known(), FrameInput(error="blur"), known()])
    assert outs[-1].decision.action == ACCEPT  # window = the two usable frames
    assert outs[-1].aggregated.window_frame_indices == [0, 2]
    assert m.summary()["invalid_records"] == 1


def test_too_many_consecutive_invalid_frames_stop_the_session_fail_closed():
    m = manager()
    outs = feed(m, [FrameInput(error="no face")] * 6)
    assert len(outs) == 4  # stops when the 4th invalid frame in a row exceeds the limit of 3
    last = outs[-1]
    assert last.finished and last.stop_reason == se.STOP_TOO_MANY_INVALID
    assert last.decision.action == REJECT and last.decision.retry_budget_exhausted
    assert not last.decision.rejected_for_unknown_person_evidence
    assert last.decision.evidence_status == "INSUFFICIENT_EVIDENCE"


def test_a_valid_frame_resets_the_invalid_streak():
    m = manager(setting_overrides={"max_consecutive_invalid_frames": 2, "max_frames": 8})
    outs = feed(m, [FrameInput(error="x"), FrameInput(error="x"), known(p=0.2),
                    FrameInput(error="x"), FrameInput(error="x"), known(p=0.2)])
    assert len(outs) == 6 and not outs[-1].finished


def test_zero_tolerance_stops_at_the_first_invalid_frame():
    out = manager(setting_overrides={"max_consecutive_invalid_frames": 0}).add_frame(FrameInput(error="x"))
    assert out.finished and out.stop_reason == se.STOP_TOO_MANY_INVALID


def test_enhancement_retry_before_any_frame_is_invalid():
    out = manager().add_frame(known(is_enhancement_retry=True))
    assert not out.record.usable and "before any frame" in out.record.invalid_reason


# ================================================== [SYNTHETIC] 5. missing conformal result
def test_missing_conformal_results_never_accept_or_reject():
    m = manager()
    frames = [known(p=None) for _ in range(5)]
    outs = feed(m, frames)
    assert all(o.decision.action == CAPTURE_ANOTHER_FRAME for o in outs)
    assert all(o.decision.evidence_status == "INSUFFICIENT_EVIDENCE" for o in outs)
    last = feed(m, [known(p=None)])[-1]  # sixth frame: budget used up
    assert last.finished and last.stop_reason == se.STOP_FRAME_LIMIT
    assert last.decision.action == REJECT and not last.decision.rejected_for_unknown_person_evidence


def test_one_frame_without_a_p_value_blocks_the_window_until_it_leaves():
    m = manager()
    outs = feed(m, [known(), known(p=None), known(), known(), known()])
    # frame 0: needs more frames. Frames 1..3: window still holds the frame without a p-value. Frame 4: it has left.
    assert [o.decision.action for o in outs[:4]] == [CAPTURE_ANOTHER_FRAME] * 4
    assert outs[-1].decision.action == ACCEPT and outs[-1].aggregated.window_frame_indices == [2, 3, 4]


def test_failed_or_insufficient_conformal_results_count_as_missing():
    bad = ConformalResult(error="Insufficient calibration data for quality category POOR", sufficient=False)
    m = manager()
    outs = feed(m, [FrameInput(os_known(), bad, q_good())] * 2)
    assert all(o.decision.action != ACCEPT for o in outs)
    odd = ConformalResult(p_value=0.001, n_calibration=5, sufficient=False)
    outs = feed(manager(), [FrameInput(os_known(), odd, q_good())] * 2)
    assert all(o.decision.action != ACCEPT for o in outs)


# ======================================================== [SYNTHETIC] 6. poor-quality frames
def test_poor_quality_alone_never_rejects_while_frames_remain():
    for frame in (lambda: unknown(q=q_dark()), lambda: unknown(q=q_tiny()), lambda: known(p=0.9, q=q_dark())):
        m = manager()
        outs = feed(m, [frame() for _ in range(5)])
        assert all(o.decision.action != REJECT for o in outs), [o.decision.action for o in outs]
        assert all(not o.decision.rejected_for_unknown_person_evidence for o in outs)


def test_poor_quality_frames_cannot_be_accepted_even_when_everything_else_is_strong():
    outs = feed(manager(), [known(q=q_dark())] * 5)
    assert all(o.decision.action != ACCEPT for o in outs)


def test_poor_quality_frame_can_request_enhancement_and_the_retry_replaces_the_frame():
    flags = dict(evidence_from_enhanced_image=True, calibration_built_on_enhanced=True)
    m = manager()
    first = m.add_frame(known(p=0.2, q=q_dark(), **flags))
    assert first.decision.action == ENHANCE_AND_RETRY and not first.finished
    retry = m.add_frame(known(p=0.2, q=q_dark(), is_enhancement_retry=True, **flags))
    assert m.frames_processed == 1  # an enhancement retry uses no frame budget
    assert [(r.frame_index, r.attempt) for r in m.history] == [(0, 0), (0, 1)]
    assert retry.aggregated.window_frame_indices == [0]  # the retry replaced its frame; it was not added
    assert retry.decision.action == CAPTURE_ANOTHER_FRAME  # enhancement budget (1 per frame) is used up
    assert retry.decision.enhancement_retries_used == 1


def test_enhancement_is_not_suggested_by_default_calibration():
    out = manager().add_frame(known(p=0.2, q=q_dark()))
    assert out.decision.action == CAPTURE_ANOTHER_FRAME


def test_run_with_enhancement_callback_and_without():
    flags = dict(evidence_from_enhanced_image=True, calibration_built_on_enhanced=True)
    calls = []

    def retry_cb(record):
        calls.append(record.frame_index)
        return known(p=0.01, q=quality(category="MODERATE", blur="MODERATE"), is_enhancement_retry=True, **flags)

    m = manager(setting_overrides={"min_valid_frames": 1, "aggregation_window": 1})
    out = m.run([known(p=0.2, q=q_dark(), **flags)], enhancement_retry=retry_cb)
    assert calls == [0] and out.decision.action == ACCEPT and m.frames_processed == 1

    m2 = manager()
    out2 = m2.run([known(p=0.2, q=q_dark(), **flags), known(p=0.2, q=q_dark(), **flags)])  # no callback
    assert out2.stop_reason == se.STOP_INPUT_EXHAUSTED and m2.frames_processed == 2


# ===================================================== [SYNTHETIC] 7. frame limit reached
def test_frame_limit_ends_the_session_fail_closed_without_claiming_unknown():
    m = manager(setting_overrides={"max_frames": 3})
    assert m.policy.frame_retry_limit == 2
    outs = feed(m, [known(p=0.2)] * 5)
    assert len(outs) == 3
    last = outs[-1]
    assert last.finished and last.stop_reason == se.STOP_FRAME_LIMIT
    assert last.decision.action == REJECT and last.decision.retry_budget_exhausted
    assert not last.decision.rejected_for_unknown_person_evidence and last.decision.evidence_status == "INSUFFICIENT_EVIDENCE"
    assert [o.decision.retry_budget_exhausted for o in outs] == [False, False, True]


def test_frame_limit_with_keep_asking_policy_flags_exhaustion():
    policy = DecisionPolicy.from_config({"on_retry_exhausted": CAPTURE_ANOTHER_FRAME})
    m = manager(setting_overrides={"max_frames": 2}, policy=policy)
    last = feed(m, [known(p=0.2)] * 4)[-1]
    assert last.finished and last.stop_reason == se.STOP_FRAME_LIMIT
    assert last.decision.action == CAPTURE_ANOTHER_FRAME and last.decision.retry_budget_exhausted


def test_the_last_frame_can_still_accept():
    m = manager(setting_overrides={"max_frames": 3})
    last = feed(m, [known(p=0.2), known(p=0.2), known(p=0.2)])[-1]
    assert last.decision.action == REJECT  # sanity: weak evidence
    m2 = manager(setting_overrides={"max_frames": 2})
    assert feed(m2, [known(), known()])[-1].decision.action == ACCEPT


def test_invalid_frames_use_up_the_frame_budget():
    m = manager(setting_overrides={"max_frames": 3})
    last = feed(m, [FrameInput(error="x"), known(), FrameInput(error="x")])[-1]
    assert last.finished and last.stop_reason == se.STOP_FRAME_LIMIT


# =========================================== [SYNTHETIC] 8. early stopping, finished state
def test_run_stops_pulling_frames_once_the_decision_is_terminal():
    pulled = []

    def stream():
        for i in range(10):
            pulled.append(i)
            yield known()

    m = manager()
    out = m.run(stream())
    assert out.decision.action == ACCEPT and out.finished
    assert pulled == [0, 1]  # the third frame was never requested


def test_frames_after_the_session_finished_are_not_processed():
    m = manager()
    feed(m, [known(), known()])
    history_before = m.history
    out = m.add_frame(known("bob"))
    assert out.error and "already finished" in out.error and out.record is None
    assert out.decision.action == ACCEPT and m.history == history_before and m.frames_processed == 2


def test_input_running_out_ends_the_session_without_a_final_claim():
    m = manager()
    out = m.run([known(p=0.2)])
    assert out.finished and out.stop_reason == se.STOP_INPUT_EXHAUSTED and out.decision.action == CAPTURE_ANOTHER_FRAME
    assert manager().run([]).decision is None


def test_stop_on_actions_is_configurable():
    m = manager(setting_overrides={"stop_on_actions": ("ACCEPT",)})
    outs = feed(m, [unknown(), unknown(), unknown()])
    assert outs[1].decision.action == REJECT and not outs[1].finished  # keeps going after REJECT
    with pytest.raises(SettingsError):
        SequentialSettings.from_config({"stop_on_actions": ("ENHANCE_AND_RETRY",)})


def test_reset_starts_a_fresh_session():
    m = manager()
    feed(m, [known(), known()])
    m.reset()
    assert not m.finished and m.frames_processed == 0 and m.history == []
    assert m.add_frame(known()).decision.action == CAPTURE_ANOTHER_FRAME


# ================================================== [SYNTHETIC] 9. consistency calculation
def test_candidate_consistency_values():
    assert candidate_consistency(["a", "a", "b"]) == ("a", pytest.approx(2 / 3), {"a": 2, "b": 1})
    assert candidate_consistency(["a", "a", "a"])[1] == 1.0
    assert candidate_consistency([]) == (None, 0.0, {})
    assert candidate_consistency([None, None]) == (None, 0.0, {})
    modal, share, counts = candidate_consistency(["a", None, "b", "b"])
    assert modal == "b" and share == pytest.approx(2 / 3) and counts == {"a": 1, "b": 2}
    assert candidate_consistency(["a", "b"])[0] == "a"  # ties go to the first claim, deterministically
    assert candidate_consistency([NO_MATCH, NO_MATCH, "a"])[0] == NO_MATCH


def test_similarity_slope_is_descriptive_only():
    assert similarity_slope([0.5, 0.6, 0.7]) == pytest.approx(0.1)
    assert similarity_slope([0.7, 0.6, 0.5]) == pytest.approx(-0.1)
    assert similarity_slope([0.5, 0.6]) is None and similarity_slope([]) is None
    assert similarity_slope([0.5, float("nan"), 0.6, 0.7]) == pytest.approx(0.1)


def test_rising_and_falling_similarity_give_the_same_decision():
    rising = feed(manager(), [known(sim=0.6), known(sim=0.7)])[-1]
    falling = feed(manager(), [known(sim=0.7), known(sim=0.6)])[-1]
    assert rising.decision.action == falling.decision.action == ACCEPT


def test_aggregate_reports_slope_and_stats():
    m = manager(setting_overrides={"max_frames": 8})
    out = feed(m, [known(sim=s, p=0.2) for s in (0.60, 0.65, 0.70, 0.75)])[-1]
    assert out.aggregated.similarity_slope_per_frame == pytest.approx(0.05)
    assert out.aggregated.similarity_stats == {"min": pytest.approx(0.65), "max": pytest.approx(0.75), "mean": pytest.approx(0.70)}


# ================================================== [SYNTHETIC] 10. evidence history
def test_history_keeps_raw_per_frame_results_in_order():
    f1, f2, f3 = known("alice", 0.81, 0.01), FrameInput(error="blur"), known("alice", 0.79, 0.02)
    m = manager()
    feed(m, [f1, f2, f3])
    h = m.history
    assert [r.frame_index for r in h] == [0, 1, 2] and [r.usable for r in h] == [True, False, True]
    assert h[0].raw is f1 and h[0].raw.open_set is f1.open_set and h[0].raw.conformal is f1.conformal
    assert (h[0].candidate, h[0].similarity, h[0].p_value, h[0].quality_category) == ("alice", 0.81, 0.01, "GOOD")
    assert h[0].frame_decision_action in ACTIONS and h[0].claim == "alice"
    assert h[1].invalid_reason and h[2].similarity == 0.79


def test_history_is_a_copy_and_inputs_are_never_modified():
    f = known()
    snapshot = (f.open_set.best_score, f.conformal.p_value, f.quality.category, list(f.open_set.candidates))
    m = manager()
    feed(m, [f, known()])
    h = m.history
    h.clear()
    assert len(m.history) == 2
    assert (f.open_set.best_score, f.conformal.p_value, f.quality.category, list(f.open_set.candidates)) == snapshot


def test_summary_is_json_safe_complete_and_label_free_by_default():
    m = manager()
    feed(m, [known(), FrameInput(error="x"), known()])
    s = m.summary()
    text = json.dumps(s)
    assert s["frames_processed"] == 3 and s["records"] == 3 and s["usable_records"] == 2 and s["invalid_records"] == 1
    assert s["final_action"] == ACCEPT and s["stop_reason"] == se.STOP_TERMINAL and s["provisional"] is True
    assert s["correlation_caution"] == CORRELATION_CAUTION and s["aggregator"] == "weakest_link_window"
    assert "alice" not in text and all("candidate" not in f for f in s["frames"])
    assert [f["claim_type"] for f in s["frames"]] == ["KNOWN", None, "KNOWN"]
    with_labels = manager(setting_overrides={"log_candidate": True})
    feed(with_labels, [known(), known()])
    assert with_labels.summary()["frames"][0]["candidate"] == "alice"


# ================================== [SYNTHETIC] 11. correlated-frame caution in aggregation
def _records(frames):
    m = manager(setting_overrides={"max_frames": 10, "aggregation_window": 5})
    for f in frames:
        m._records.append(m._make_record(f, False))
        m._frames_processed += 1
    return m, m._records


def test_aggregated_p_value_is_one_of_the_frame_p_values_never_a_product_or_fisher():
    m, recs = _records([known(p=0.04, sim=0.8 + 0.001 * i) for i in range(5)])
    agg = m.aggregator.aggregate(recs, m.policy, m.settings)
    assert agg.decision_input.conformal.p_value == 0.04  # not 0.04**5, not Fisher's chi-square value
    assert any(agg.decision_input.conformal is r.raw.conformal for r in recs)
    assert agg.decision_input.num_frames == 5  # frames are counted, evidence is not inflated


def test_p_value_choice_is_the_weakest_link_in_each_direction():
    m, recs = _records([known(p=p) for p in (0.01, 0.04, 0.02)])
    assert m.aggregator.aggregate(recs, m.policy, m.settings).decision_input.conformal.p_value == 0.04  # match claim: largest p
    m, recs = _records([unknown(p=p) for p in (0.9, 0.6, 0.7)])
    assert m.aggregator.aggregate(recs, m.policy, m.settings).decision_input.conformal.p_value == 0.6  # unknown claim: smallest p


def test_more_repeated_frames_never_make_the_p_value_smaller():
    values = []
    for n in (2, 3, 5):
        m, recs = _records([known(p=0.04)] * n)
        values.append(m.aggregator.aggregate(recs, m.policy, m.settings).decision_input.conformal.p_value)
    assert values == [0.04, 0.04, 0.04]


def test_open_set_and_quality_also_come_from_the_weakest_frame():
    frames = [known(sim=0.9, q=q_good()), known(sim=0.6, q=quality(category="MODERATE", blur="MODERATE")), known(sim=0.8)]
    m, recs = _records(frames)
    agg = m.aggregator.aggregate(recs, m.policy, m.settings)
    assert agg.decision_input.open_set.best_score == 0.6 and agg.decision_input.quality.category == "MODERATE"
    assert agg.representative == {"open_set": 1, "conformal": 0, "quality": 1}


def test_open_set_uses_the_frame_with_the_least_margin_slack():
    wide = FrameInput(os_known(0.95, second=0.2), cf(0.01), q_good())
    narrow = FrameInput(os_known(0.90, second=0.88), cf(0.01), q_good())  # lower sim is not the issue: margin is
    m, recs = _records([wide, narrow])
    agg = m.aggregator.aggregate(recs, m.policy, m.settings)
    assert agg.decision_input.open_set is narrow.open_set
    assert feed(manager(), [wide, narrow])[-1].decision.action != ACCEPT  # ambiguous candidates block ACCEPT


def test_the_same_frame_repeated_does_not_count_twice():
    m = manager()
    outs = feed(m, [known(source_id="f1"), known(source_id="f1")])
    assert not outs[1].record.usable and "duplicate source_id" in outs[1].record.invalid_reason
    assert outs[1].decision.action == CAPTURE_ANOTHER_FRAME  # still only one usable frame
    assert feed(manager(), [known(source_id="f1"), known(source_id="f2")])[-1].decision.action == ACCEPT


def test_every_aggregation_carries_the_correlation_caution_and_no_combining_code_exists():
    agg = AggregatedEvidence()
    assert CORRELATION_CAUTION in agg.notes
    assert CORRELATION_CAUTION in feed(manager(), [known(), known()])[-1].aggregated.notes
    source = Path(se.__file__).read_text(encoding="utf-8")
    code_only = "\n".join(l for l in source.splitlines() if not l.strip().startswith(("#", '"', "-", "*")))
    for banned in ("np.prod(", "math.prod(", "scipy", "chi2", "np.log(p", "stouffer"):
        assert banned not in code_only.lower(), banned


def test_frames_are_never_added_to_the_calibration_set():
    cal = build_calibration_set(
        [CalibrationInput(f"c{i}", f"s{i}", _stranger(0.02 * i, 200 + i), "GOOD") for i in range(5)], _gallery()
    ).calibration_set
    before = len(cal)
    feed(manager(), [known(), known()])
    assert len(cal) == before


# ===================================================== [SYNTHETIC] 12. decision-engine integration
def test_manager_policy_takes_its_frame_budget_from_the_sequential_settings():
    base = DecisionPolicy.from_config()
    m = manager(setting_overrides={"max_frames": 9, "min_valid_frames": 3, "aggregation_window": 4})
    assert m.policy.frame_retry_limit == 8 and m.policy.min_frames_for_accept == 3
    assert m.base_policy.frame_retry_limit == base.frame_retry_limit and m.base_policy.min_frames_for_accept == 1


def test_final_decision_equals_the_engine_applied_to_the_aggregated_evidence():
    m = manager()
    out = feed(m, [known(p=0.2), known(p=0.2)])[-1]
    replay = decide(
        DecisionInput(**{**out.aggregated.decision_input.__dict__, "retry": RetryState(0, 1)}), m.policy
    )
    assert out.decision.action == replay.action and out.decision.reason_code == replay.reason_code


def test_engine_sees_frame_count_retry_counters_and_aggregated_objects():
    m = manager()
    out = feed(m, [known(), FrameInput(error="x")])[-1]
    d = out.decision
    assert d.frame_retries_used == 1 and d.enhancement_retries_used == 0
    assert out.aggregated.decision_input.num_frames == 1
    assert d.policy["policy_version"] == m.policy.policy_version and d.policy["frame_retry_limit"] == 5


def test_per_frame_decisions_can_be_logged_with_the_step8_logger(tmp_path):
    log = DecisionLogger(tmp_path / "decisions.jsonl")
    feed(manager(decision_logger=log), [known(), known()])
    assert [r["action"] for r in log.read_all()] == [CAPTURE_ANOTHER_FRAME, ACCEPT]


def test_all_four_actions_are_reachable_through_the_session():
    seen = set()
    flags = dict(evidence_from_enhanced_image=True, calibration_built_on_enhanced=True)
    seen |= {o.decision.action for o in feed(manager(), [known(), known()])}
    seen |= {o.decision.action for o in feed(manager(), [unknown(), unknown()])}
    seen.add(manager().add_frame(known(p=0.2, q=q_dark(), **flags)).decision.action)
    assert seen == set(ACTIONS)


def test_one_high_similarity_frame_never_accepts_in_any_configuration():
    # (min_valid_frames=1 is excluded on purpose: it explicitly allows one fully-qualified frame to ACCEPT.)
    for overrides in ({}, {"max_frames": 2}, {"min_candidate_consistency": 0.6}, {"aggregation_window": 5}):
        for frame in (known(sim=1.0, p=0.01), known(sim=1.0, p=0.01, source_id="a")):
            out = manager(setting_overrides=overrides).add_frame(frame)
            assert out.decision.action != ACCEPT, overrides


# =================================================== [SYNTHETIC] settings and replaceability
@pytest.mark.parametrize(
    "bad",
    [
        {"max_frames": 0}, {"max_frames": 1.5}, {"min_valid_frames": 0}, {"aggregation_window": 1, "min_valid_frames": 2},
        {"min_valid_frames": 7}, {"min_candidate_consistency": 0.5}, {"min_candidate_consistency": 1.5},
        {"max_consecutive_invalid_frames": -1}, {"log_candidate": "yes"}, {"made_up": 1},
    ],
)
def test_invalid_settings_are_refused(bad):
    with pytest.raises(SettingsError):
        SequentialSettings.from_config(bad)


def test_every_setting_is_documented_as_provisional():
    assert set(config.SEQUENTIAL) <= set(config.SEQUENTIAL_STATUS)
    assert all("PROVISIONAL" in v for v in config.SEQUENTIAL_STATUS.values())
    before = dict(config.SEQUENTIAL)
    SequentialSettings.from_config({"max_frames": 20})
    assert config.SEQUENTIAL == before


def test_the_aggregation_method_is_replaceable():
    class LatestFrameOnly:
        name = "latest_frame_only"

        def aggregate(self, records, policy, settings):
            usable = [r for r in records if r.usable]
            agg = AggregatedEvidence(consistent=True, claim_type="KNOWN")
            if usable:
                f = usable[-1].raw
                agg.decision_input = DecisionInput(open_set=f.open_set, conformal=f.conformal, quality=f.quality,
                                                   num_frames=len(usable))
                agg.window_frame_indices = [usable[-1].frame_index]
            return agg

    m = manager(aggregator=LatestFrameOnly())
    out = feed(m, [known(), known()])[-1]
    assert out.decision.action == ACCEPT and m.summary()["aggregator"] == "latest_frame_only"
    with pytest.raises(SettingsError):
        SequentialEvidenceManager(aggregator=object())


# =============================================================== [SYNTHETIC] logging
def fixed_clock():
    return datetime(2031, 5, 6, 7, 8, 9, tzinfo=timezone.utc)


def test_finished_session_is_logged_once_with_summaries_only(tmp_path):
    log = SequentialLogger(tmp_path / "sub" / "seq.jsonl", clock=fixed_clock)
    m = manager(sequential_logger=log)
    out = m.run([known(), known(), known()])
    rows = log.read_all()
    assert len(rows) == 1 and out.finished
    row = rows[0]
    assert row["timestamp"] == "2031-05-06T07:08:09+00:00" and row["final_action"] == ACCEPT
    assert row["stop_reason"] == se.STOP_TERMINAL and row["frames_processed"] == 2
    text = json.dumps(row)
    assert "alice" not in text and not any(k in text.lower() for k in ("embedding", "pixel", "c:\\"))
    m.add_frame(known())  # ignored: the session is finished and nothing more is logged
    assert len(log.read_all()) == 1


def test_unfinished_sessions_are_not_logged_until_they_end(tmp_path):
    log = SequentialLogger(tmp_path / "seq.jsonl")
    m = manager(sequential_logger=log)
    m.add_frame(known(p=0.2))
    assert log.read_all() == []
    m.run([])
    assert len(log.read_all()) == 1 and log.read_all()[0]["stop_reason"] == se.STOP_INPUT_EXHAUSTED


def test_log_write_failure_does_not_affect_the_session(tmp_path):
    blocked = tmp_path / "dir.jsonl"
    blocked.mkdir()
    m = manager(sequential_logger=SequentialLogger(blocked))
    assert m.run([known(), known()]).decision.action == ACCEPT


def test_default_log_location_is_local_and_separate_from_face_data():
    assert SequentialLogger().path == config.SEQUENTIAL_LOG_FILE and config.SEQUENTIAL_LOG_FILE.parent == config.DATA_DIR


# ============================================================ [SWEEP] safety properties
def test_random_sessions_respect_the_safety_rules():
    rng = np.random.default_rng(config.CONFORMAL["random_seed"])
    base = DecisionPolicy.from_config()
    kinds = ["known", "known_other", "unknown", "invalid", "no_p", "poor", "weak", "ambiguous"]
    accepts = rejects = 0
    for _ in range(400):
        n_frames = int(rng.integers(1, 8))
        m = manager(setting_overrides={"max_frames": n_frames, "min_valid_frames": min(2, n_frames)})
        for _ in range(8):
            kind = kinds[rng.integers(len(kinds))]
            frame = {
                "known": lambda: known(sim=float(rng.uniform(0.5, 1))),
                "known_other": lambda: known("bob", sim=float(rng.uniform(0.5, 1))),
                "unknown": lambda: unknown(sim=float(rng.uniform(0, 0.45)), p=float(rng.uniform(0.5, 1))),
                "invalid": lambda: FrameInput(error="x"),
                "no_p": lambda: known(p=None),
                "poor": lambda: known(q=q_dark()),
                "weak": lambda: known(p=float(rng.uniform(0.06, 0.4))),
                "ambiguous": lambda: FrameInput(os_known(0.9, second=0.89), cf(0.01), q_good()),
            }[kind]()
            out = m.add_frame(frame)
            assert out.decision.action in ACTIONS
            if out.finished:
                break
        d = m.last_decision
        window = [r for r in m.history if r.usable][-m.settings.aggregation_window:]
        if d.action == ACCEPT:
            accepts += 1
            support = [r for r in window]
            assert len(support) >= m.settings.min_valid_frames
            assert len({r.claim for r in support}) == 1 and support[0].claim != NO_MATCH
            assert all(r.frame_decision_action == ACCEPT for r in support)  # every frame passes alone
        if d.action == REJECT and d.rejected_for_unknown_person_evidence:
            rejects += 1
            assert len(window) >= m.settings.min_valid_frames
            assert all(r.claim == NO_MATCH and r.quality_category == "GOOD" for r in window)
        if d.action == REJECT and not d.rejected_for_unknown_person_evidence:
            assert d.retry_budget_exhausted and d.evidence_status == "INSUFFICIENT_EVIDENCE"
        assert m.frames_processed <= m.settings.max_frames
    assert accepts > 0 and rejects > 0  # the sweep exercised both terminal paths


# ================================================================== [MOCKED] pipeline
class FakeDetector:
    def __init__(self, boxes=None, probs=None):
        self.boxes, self.probs = boxes, probs

    def detect(self, img, landmarks=False):
        return self.boxes, self.probs, None


class CountingModel:
    def __init__(self, vec):
        self.vec, self.calls = np.asarray(vec, np.float32), 0

    def __call__(self, batch):
        self.calls += batch.shape[0]
        return torch.from_numpy(np.stack([self.vec] * batch.shape[0]))


def _unit(i):
    v = np.zeros(EMBEDDING_DIM, np.float32)
    v[i] = 1.0
    return v


def _stranger(sim, axis):
    v = np.zeros(EMBEDDING_DIM, np.float64)
    v[0], v[axis] = sim, np.sqrt(1 - sim * sim)
    return v.astype(np.float32)


def _gallery():
    return EnrollmentDB(np.stack([_unit(0), _unit(1), _unit(2)]), ["alice", "bob", "carol"], "vggface2")


@pytest.fixture
def world(tmp_path):
    gallery = _gallery()
    cal = build_calibration_set(
        [CalibrationInput(f"c{i}", f"stranger_{i}", _stranger(0.02 * i, 200 + i), "GOOD") for i in range(30)], gallery
    ).calibration_set
    paths = []
    for k in range(4):
        p = tmp_path / f"f{k}.png"
        rng = np.random.default_rng(k)
        Image.fromarray(np.clip(rng.normal(128, 60, (160, 160, 3)), 0, 255).astype(np.uint8)).save(p)
        paths.append(p)
    det = FakeDetector(np.array([[10.0, 10.0, 110.0, 110.0]]), np.array([0.99]))
    return gallery, cal, paths, det


def test_image_sequence_accepts_and_does_not_process_unused_images(world, tmp_path):
    gallery, cal, paths, det = world
    model = CountingModel(_unit(1))
    m = manager(sequential_logger=SequentialLogger(tmp_path / "s.jsonl"))
    out = m.run(frames_from_images(paths, cal, gallery, model, det))
    assert out.decision.action == ACCEPT and out.decision.candidate == "bob"
    assert model.calls == 2 and m.frames_processed == 2  # images 3 and 4 were never touched


def test_image_sequence_rejects_a_synthetic_stranger(world):
    gallery, cal, paths, det = world
    m = manager()
    out = m.run(frames_from_images(paths, cal, gallery, CountingModel(_stranger(0.05, 300)), det))
    assert out.decision.action == REJECT and out.decision.rejected_for_unknown_person_evidence


def test_image_sequence_survives_missing_and_faceless_images(world, tmp_path):
    gallery, cal, paths, det = world
    images = [tmp_path / "missing.png", paths[0], paths[1]]
    m = manager()
    out = m.run(frames_from_images(images, cal, gallery, CountingModel(_unit(0)), det))
    assert [r.usable for r in m.history] == [False, True, True] and out.decision.action == ACCEPT
    m2 = manager()
    m2.run(frames_from_images(paths[:2], cal, gallery, CountingModel(_unit(0)), FakeDetector(None, [None])))
    assert [r.usable for r in m2.history] == [False, False]
    two = FakeDetector(np.array([[0.0, 0.0, 50.0, 50.0], [60.0, 60.0, 110.0, 110.0]]), np.array([0.99, 0.99]))
    m3 = manager()
    m3.run(frames_from_images(paths[:1], cal, gallery, CountingModel(_unit(0)), two))
    assert "2 faces" in m3.history[0].invalid_reason


def test_image_pipeline_writes_nothing_into_data_folders(world):
    gallery, cal, paths, det = world
    before = sorted(p.name for p in config.DATA_DIR.rglob("*"))
    manager().run(frames_from_images(paths, cal, gallery, CountingModel(_unit(0)), det))
    assert sorted(p.name for p in config.DATA_DIR.rglob("*")) == before


# ================================================================== [REAL FACE]
def test_real_face_frames_run_through_the_session(world):
    env = os.environ.get("FACE_TEST_IMAGE")
    found = [Path(env)] if env and Path(env).is_file() else sorted(config.TEST_DIR.glob("*.jp*g")) + sorted(config.TEST_DIR.glob("*.png"))
    if not found:
        pytest.skip("No real face image. Put one in data/test/ or set FACE_TEST_IMAGE.")
    from modules.face_detection import create_detector
    from modules.face_recognition import ModelLoadError, load_model

    gallery, cal, _, _ = world
    try:
        model = load_model(device="cpu")
    except ModelLoadError as exc:
        pytest.skip(f"Real weights unavailable: {exc}")
    m = manager()
    out = m.run(frames_from_images(found[:3], cal, gallery, model, create_detector(device="cpu")))
    # Gallery and calibration are synthetic, so only the plumbing is checked, not the decision.
    assert out.finished and m.frames_processed >= 1


# ============================ [SYNTHETIC] Step 12 audit fix: enhanced calibration flag propagation
def test_enhanced_calibration_flag_reaches_the_engine_through_the_session():
    m = manager()
    out = m.add_frame(known(p=0.2, q=q_dark(), enhanced_calibration_available=True))
    assert out.decision.action == ENHANCE_AND_RETRY
    assert m.history[0].frame_decision_action == ENHANCE_AND_RETRY
    plain = manager().add_frame(known(p=0.2, q=q_dark()))
    assert plain.decision.action == CAPTURE_ANOTHER_FRAME
