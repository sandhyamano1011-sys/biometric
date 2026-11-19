"""Known-answer tests for modules/evaluation_metrics.py.

Every expected value below was worked out by hand (shown in the comments), so these tests
verify the metric formulas themselves. They involve no face data.
"""
import math

import numpy as np
import pytest

from modules import evaluation_metrics as EM


# ================================================================ Wilson
def test_wilson_interval_known_values():
    lo, hi = EM.wilson_interval(5, 10)
    # p = 0.5, n = 10, z = 1.96: centre 0.5, half-width 1.96*sqrt(0.025 + 0.009604)/1.38415 = 0.26340
    assert lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)
    lo, hi = EM.wilson_interval(0, 10)
    assert lo == 0.0 and hi == pytest.approx(3.8415 / 13.8415, abs=1e-4)  # z^2 / (n + z^2)
    lo, hi = EM.wilson_interval(10, 10)
    assert hi == 1.0 and lo == pytest.approx(10 / 13.8415, abs=1e-4)


def test_wilson_handles_empty_and_rejects_invalid_counts():
    assert EM.wilson_interval(0, 0) == (None, None)
    for k, n in ((3, 2), (-1, 5), (1, -1), (1.5, 3)):
        with pytest.raises(ValueError):
            EM.wilson_interval(k, n)


def test_rate_reports_counts_and_none_for_empty_denominator():
    assert EM.rate(3, 4)["value"] == 0.75 and EM.rate(3, 4)["k"] == 3 and EM.rate(3, 4)["n"] == 4
    assert EM.rate(0, 0)["value"] is None and EM.rate(0, 0)["ci_low"] is None


# ============================================================ outcomes
def _recs(spec):
    out = []
    for is_genuine, action, correct, n in spec:
        for _ in range(n):
            out.append({"is_genuine": is_genuine, "true_label": "a" if is_genuine else None, "action": action,
                        "predicted": ("a" if correct else "b") if action == "ACCEPT" else None})
    return out


EXAMPLE = _recs([
    (True, "ACCEPT", True, 6),                 # correct accepts
    (True, "ACCEPT", False, 1),                # misidentification
    (True, "REJECT", None, 2),
    (True, "CAPTURE_ANOTHER_FRAME", None, 1),  # unresolved genuine
    (False, "ACCEPT", None, 1),                # false identification of an unknown person
    (False, "REJECT", None, 6),
    (False, "NO_FACE", None, 1),               # unresolved unknown (failure to acquire)
])


def test_outcome_counts_on_a_hand_worked_example():
    c = EM.count_outcomes(EXAMPLE)
    assert c == {"genuine_correct_accept": 6, "genuine_wrong_accept": 1, "genuine_reject": 2, "genuine_unresolved": 1,
                 "unknown_accept": 1, "unknown_reject": 6, "unknown_unresolved": 1,
                 "genuine_total": 10, "unknown_total": 8}


def test_recognition_metrics_on_a_hand_worked_example():
    m = EM.recognition_metrics(EM.count_outcomes(EXAMPLE))
    assert m["TAR"]["value"] == pytest.approx(0.6) and (m["TAR"]["k"], m["TAR"]["n"]) == (6, 10)
    assert m["FRR"]["value"] == pytest.approx(0.2)
    assert m["misidentification_rate"]["value"] == pytest.approx(0.1)
    assert m["genuine_unresolved_rate"]["value"] == pytest.approx(0.1)
    assert m["FAR"]["value"] == pytest.approx(1 / 8) and m["FAR"]["n"] == 8
    assert m["unknown_rejection_rate"]["value"] == pytest.approx(6 / 8)
    assert m["false_identification_rate"]["value"] == pytest.approx(2 / 18)
    assert m["precision"]["value"] == pytest.approx(6 / 8)       # 6 correct of 8 accepts (6 + 1 + 1)
    assert m["recall"]["value"] == pytest.approx(0.6)
    assert m["F1"]["value"] == pytest.approx(2 * 0.75 * 0.6 / 1.35)  # 0.6667


def test_metrics_with_missing_classes_are_not_computed():
    only_genuine = EM.recognition_metrics(EM.count_outcomes(_recs([(True, "REJECT", None, 3)])))
    assert only_genuine["FAR"]["value"] is None and only_genuine["TAR"]["value"] == 0.0
    assert only_genuine["precision"]["value"] is None and only_genuine["F1"]["value"] is None
    empty = EM.recognition_metrics(EM.count_outcomes([]))
    assert all(v["value"] is None for v in empty.values())


def test_decision_rates_example():
    recs = [{"action": "ACCEPT"}, {"action": "REJECT", "fail_closed": True}, {"action": "REJECT"},
            {"action": "CAPTURE_ANOTHER_FRAME"}, {"action": "NO_FACE", "no_face": True}]
    d = EM.decision_rates(recs)
    assert d["accept_rate"]["value"] == 0.2 and d["reject_rate"]["value"] == 0.4
    assert d["capture_another_frame_rate"]["value"] == 0.2 and d["enhance_and_retry_rate"]["value"] == 0.0
    assert d["unresolved_rate"]["value"] == 0.4 and d["no_face_rate"]["value"] == 0.2
    assert d["fail_closed_reject_rate"]["value"] == 0.2


def test_decision_consistency_example():
    c = EM.decision_consistency({"s1": ["A", "A", "B"], "s2": ["C", "C"], "s3": ["A"]})
    assert c["n_groups"] == 2 and c["value"] == pytest.approx((2 / 3 + 1) / 2)
    assert EM.decision_consistency({"s": ["A"]})["value"] is None


# ================================================================== ROC
def test_open_set_roc_hand_worked_example():
    # genuine scores 0.9, 0.8, 0.4 (all correct at rank 1); unknown 0.7, 0.3
    r = EM.open_set_roc([0.9, 0.8, 0.4], [True, True, True], [0.7, 0.3])
    pts = list(zip(r["far"], r["dir"]))
    assert pts[0] == (0.0, 0.0) and pts[-1] == (1.0, 1.0)
    assert (0.5, pytest.approx(2 / 3)) in [(a, pytest.approx(b)) for a, b in pts] or any(
        a == 0.5 and abs(b - 2 / 3) < 1e-9 for a, b in pts)
    # AUC = share of (genuine, unknown) pairs ordered correctly = 5/6
    assert r["auc"] == pytest.approx(5 / 6)
    # EER: between (FAR 0, FRR 1/3) and (FAR 0.5, FRR 1/3): crossing at FAR = FRR = 1/3
    assert r["eer"] == pytest.approx(1 / 3)


def test_open_set_roc_perfect_and_uninformative_scores():
    perfect = EM.open_set_roc([0.9, 0.8], [True, True], [0.2, 0.1])
    assert perfect["auc"] == pytest.approx(1.0) and perfect["eer"] == pytest.approx(0.0)
    same = EM.open_set_roc([0.5], [True], [0.5])
    assert same["auc"] == pytest.approx(0.5) and same["eer"] == pytest.approx(0.5)


def test_open_set_roc_auc_matches_mann_whitney_for_continuous_scores():
    rng = np.random.default_rng(0)
    g, u = rng.normal(1, 1, 200), rng.normal(0, 1, 150)
    r = EM.open_set_roc(g, [True] * 200, u)
    mw = np.mean(g[:, None] > u[None, :])
    assert r["auc"] == pytest.approx(mw, abs=1e-9)


def test_rank1_errors_cap_the_detection_rate():
    r = EM.open_set_roc([0.9, 0.8, 0.7, 0.6], [True, False, True, True], [0.1])
    assert max(r["dir"]) == pytest.approx(0.75) and r["rank1_errors"] == 1


def test_roc_needs_both_classes_and_finite_scores():
    assert EM.open_set_roc([], [], [0.1]) is None and EM.open_set_roc([0.5], [True], []) is None
    with pytest.raises(ValueError):
        EM.open_set_roc([float("nan")], [True], [0.1])


# ======================================================= conformal check
def test_conformal_empirical_check_counts():
    chk = EM.conformal_empirical_check([0.01, 0.05, 0.2, 0.6, 1.0, None], alpha=0.05)
    assert chk["n"] == 5 and chk["share_p_le_alpha"]["k"] == 2 and chk["share_p_le_alpha"]["value"] == pytest.approx(0.4)
    assert sum(chk["histogram_counts"]) == 5
    with pytest.raises(ValueError):
        EM.conformal_empirical_check([0.0], 0.05)


def test_conformal_check_on_exchangeable_simulation_is_near_alpha():
    """Simulation (exchangeable by construction): checks the check, not real data."""
    rng = np.random.default_rng(42)
    n, trials = 99, 4000
    cal = rng.normal(size=(trials, n))
    q = rng.normal(size=trials)
    p = (1 + (cal >= q[:, None]).sum(1)) / (n + 1)
    chk = EM.conformal_empirical_check(p, 0.05)
    assert chk["share_p_le_alpha"]["value"] <= 0.05 + 0.015


# ============================================================ bootstrap & stats
def test_cluster_bootstrap_is_reproducible_and_resamples_clusters():
    items = [{"id": i // 3, "x": float(i % 2)} for i in range(30)]
    stat = lambda s: float(np.mean([x["x"] for x in s]))
    a = EM.cluster_bootstrap_ci(items, lambda x: x["id"], stat, 500, seed=1)
    b = EM.cluster_bootstrap_ci(items, lambda x: x["id"], stat, 500, seed=1)
    assert a == b and a[0] <= stat(items) <= a[1] and a[2] == 500
    assert EM.cluster_bootstrap_ci(items[:3], lambda x: x["id"], stat, 100) == (None, None, 0)  # one cluster


def test_summary_stats_known_values():
    s = EM.summary_stats(range(1, 101))
    assert s["n"] == 100 and s["mean"] == 50.5 and s["median"] == 50.5
    assert s["p95"] == pytest.approx(95.05) and s["min"] == 1 and s["max"] == 100
    assert EM.summary_stats([None, float("nan")])["n"] == 0
