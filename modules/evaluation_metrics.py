"""Evaluation metrics for open-set face recognition experiments (Step 12).

Pure functions with explicit numerators and denominators. A metric whose denominator is zero
is reported as None ("not computable"), never as 0 or 1.

Open-set terminology used here (one decision per probe)
    Genuine (mated) probe: a held-out image of an ENROLLED identity.
    Unknown (non-mated) probe: an image of an identity that is NOT enrolled.

    For a genuine probe the outcome is one of:
        correct_accept     ACCEPT with the true identity
        wrong_accept       ACCEPT with another enrolled identity (misidentification)
        reject             REJECT
        unresolved         anything else (CAPTURE_ANOTHER_FRAME / ENHANCE_AND_RETRY left open,
                           or no face detected = failure to acquire)
    For an unknown probe: accept (false identification), reject, unresolved.

    TAR  = correct_accept / genuine            (true accept / detection-and-identification rate)
    FRR  = reject / genuine                    (explicit false rejections; unresolved counted apart)
    FAR  = unknown accept / unknown            (false identification of unknown people)
    Misidentification rate = wrong_accept / genuine
    Unknown rejection rate = unknown reject / unknown
    Precision = correct_accept / all accepts;  Recall = TAR;  F1 = 2PR / (P + R)
    These follow the usual open-set identification definitions (e.g. FPIR/FNIR in ISO/IEC 19795);
    they are stated here so every number in the results can be recomputed from the counts.

Confidence intervals
    wilson_interval: Wilson score interval for a binomial proportion. It assumes independent
    trials. Several images of one person are NOT independent, so cluster_bootstrap_ci (resampling
    identities, not images) is also provided and preferred for headline numbers.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

Z95 = 1.959963984540054  # two-sided 95 %


# ======================================================== proportions & CIs
def wilson_interval(k: int, n: int, z: float = Z95) -> Tuple[Optional[float], Optional[float]]:
    """Wilson score interval for k successes in n trials. (None, None) when n == 0."""
    if not isinstance(k, (int, np.integer)) or not isinstance(n, (int, np.integer)) or n < 0 or k < 0 or k > n:
        raise ValueError(f"Invalid counts k={k}, n={n}.")
    if n == 0:
        return None, None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo, hi = max(0.0, centre - half), min(1.0, centre + half)
    # the exact endpoints are 0 when k == 0 and 1 when k == n; avoid floating-point round-off there
    return (0.0 if k == 0 else lo), (1.0 if k == n else hi)


def rate(k: int, n: int) -> Dict[str, Any]:
    """{'k', 'n', 'value', 'ci_low', 'ci_high'}; value None when n == 0."""
    lo, hi = wilson_interval(int(k), int(n))
    return {"k": int(k), "n": int(n), "value": (k / n) if n else None, "ci_low": lo, "ci_high": hi}


def cluster_bootstrap_ci(
    items: Sequence[Any],
    cluster_of: Callable[[Any], Any],
    statistic: Callable[[Sequence[Any]], Optional[float]],
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> Tuple[Optional[float], Optional[float], int]:
    """Percentile bootstrap CI that resamples whole clusters (identities) with replacement.

    Returns (low, high, n_valid_replicates). (None, None, 0) if there are fewer than 2 clusters or
    the statistic is never computable.
    """
    groups: Dict[Any, List[Any]] = {}
    for it in items:
        groups.setdefault(cluster_of(it), []).append(it)
    keys = sorted(groups, key=str)
    if len(keys) < 2:
        return None, None, 0
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(int(n_boot)):
        pick = rng.integers(0, len(keys), len(keys))
        sample = [x for i in pick for x in groups[keys[i]]]
        v = statistic(sample)
        if v is not None and math.isfinite(v):
            stats.append(v)
    if not stats:
        return None, None, 0
    a = (1 - level) / 2
    return float(np.quantile(stats, a)), float(np.quantile(stats, 1 - a)), len(stats)


# ================================================= open-set outcome counting
GENUINE_OUTCOMES = ("correct_accept", "wrong_accept", "reject", "unresolved")
UNKNOWN_OUTCOMES = ("accept", "reject", "unresolved")


def classify_outcome(is_genuine: bool, true_label: Optional[str], action: str, predicted: Optional[str]) -> str:
    """Map one final decision to an outcome category (see module docstring)."""
    if action == "ACCEPT":
        if not is_genuine:
            return "accept"
        return "correct_accept" if predicted is not None and predicted == true_label else "wrong_accept"
    if action == "REJECT":
        return "reject"
    return "unresolved"


def count_outcomes(records: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    """Count outcomes. Each record needs: is_genuine, true_label, action, predicted."""
    c = Counter()
    for r in records:
        prefix = "genuine_" if r["is_genuine"] else "unknown_"
        c[prefix + classify_outcome(r["is_genuine"], r.get("true_label"), r["action"], r.get("predicted"))] += 1
        c["genuine_total" if r["is_genuine"] else "unknown_total"] += 1
    out = {f"genuine_{o}": c[f"genuine_{o}"] for o in GENUINE_OUTCOMES}
    out.update({f"unknown_{o}": c[f"unknown_{o}"] for o in UNKNOWN_OUTCOMES})
    out["genuine_total"], out["unknown_total"] = c["genuine_total"], c["unknown_total"]
    return out


def recognition_metrics(counts: Dict[str, int]) -> Dict[str, Dict[str, Any]]:
    """TAR, FRR, FAR, misidentification, unknown rejection, unresolved rates, precision, recall, F1."""
    g, u = counts["genuine_total"], counts["unknown_total"]
    ca, wa = counts["genuine_correct_accept"], counts["genuine_wrong_accept"]
    ua = counts["unknown_accept"]
    accepts = ca + wa + ua
    m = {
        "TAR": rate(ca, g),
        "FRR": rate(counts["genuine_reject"], g),
        "misidentification_rate": rate(wa, g),
        "genuine_unresolved_rate": rate(counts["genuine_unresolved"], g),
        "FAR": rate(ua, u),
        "unknown_rejection_rate": rate(counts["unknown_reject"], u),
        "unknown_unresolved_rate": rate(counts["unknown_unresolved"], u),
        "false_identification_rate": rate(ua + wa, g + u),
        "precision": rate(ca, accepts),
        "recall": rate(ca, g),
    }
    p, r = m["precision"]["value"], m["recall"]["value"]
    f1 = None if p is None or r is None or (p + r) == 0 else 2 * p * r / (p + r)
    m["F1"] = {"k": None, "n": None, "value": f1, "ci_low": None, "ci_high": None}
    return m


# ================================================================ decisions
ACTIONS = ("ACCEPT", "REJECT", "ENHANCE_AND_RETRY", "CAPTURE_ANOTHER_FRAME")


def decision_rates(records: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Share of final actions. Records need 'action'; optional 'fail_closed' and 'no_face'.

    unresolved = final action is neither ACCEPT nor REJECT (includes failures to acquire a face).
    fail_closed_reject = REJECT made only because the retry budget ran out (not unknown-person evidence).
    """
    recs = list(records)
    n = len(recs)
    acts = Counter(r["action"] for r in recs)
    out = {f"{a.lower()}_rate": rate(acts.get(a, 0), n) for a in ACTIONS}
    out["unresolved_rate"] = rate(sum(1 for r in recs if r["action"] not in ("ACCEPT", "REJECT")), n)
    out["no_face_rate"] = rate(sum(1 for r in recs if r.get("no_face")), n)
    out["fail_closed_reject_rate"] = rate(sum(1 for r in recs if r["action"] == "REJECT" and r.get("fail_closed")), n)
    return out


def decision_consistency(groups: Dict[Any, Sequence[str]]) -> Dict[str, Any]:
    """Mean share of decisions in each group that equal the group's most common decision.

    Groups with a single decision are skipped (consistency is undefined for them).
    """
    shares = []
    for actions in groups.values():
        acts = list(actions)
        if len(acts) < 2:
            continue
        shares.append(Counter(acts).most_common(1)[0][1] / len(acts))
    return {"value": float(np.mean(shares)) if shares else None, "n_groups": len(shares)}


# ====================================================================== ROC
def open_set_roc(
    genuine_scores: Sequence[float],
    genuine_rank1_correct: Sequence[bool],
    unknown_scores: Sequence[float],
) -> Optional[Dict[str, Any]]:
    """Open-set ROC (DIR versus FAR) for a score where higher means "more likely a known person".

    For each threshold t:
        FAR(t) = share of unknown probes with score >= t
        DIR(t) = share of genuine probes whose top-1 identity is correct AND score >= t
    FRR(t) = 1 - DIR(t) (rejections plus misidentifications). The curve can end below DIR = 1
    when some genuine probes are misidentified at rank 1.

    Returns None if either class is empty.
    """
    g = np.asarray(genuine_scores, dtype=float)
    ok = np.asarray(genuine_rank1_correct, dtype=bool)
    u = np.asarray(unknown_scores, dtype=float)
    if g.size == 0 or u.size == 0 or g.size != ok.size:
        return None
    if not (np.all(np.isfinite(g)) and np.all(np.isfinite(u))):
        raise ValueError("ROC scores must be finite.")
    thresholds = np.unique(np.concatenate([g, u]))[::-1]
    far = [0.0]
    dir_ = [0.0]
    ts = [float("inf")]
    for t in thresholds:
        ts.append(float(t))
        far.append(float(np.mean(u >= t)))
        dir_.append(float(np.mean(ok & (g >= t))))
    far_a, dir_a = np.asarray(far), np.asarray(dir_)
    # extend to FAR = 1 at the final DIR (any threshold below every score)
    if far_a[-1] < 1.0:
        far_a, dir_a = np.append(far_a, 1.0), np.append(dir_a, dir_a[-1])
        ts.append(float("-inf"))
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    auc = float(trapezoid(dir_a, far_a))
    # EER: FAR rises and FRR falls along the curve, so FAR - FRR is non-decreasing; find where it
    # crosses zero and interpolate linearly between the neighbouring operating points.
    frr = 1.0 - dir_a
    diff = far_a - frr
    eer = None
    idx = np.where(diff >= 0)[0]
    if idx.size:
        i = int(idx[0])
        if i == 0 or diff[i] == 0:
            eer = float((far_a[i] + frr[i]) / 2)
        else:
            lam = -diff[i - 1] / (diff[i] - diff[i - 1])
            eer = float(far_a[i - 1] + lam * (far_a[i] - far_a[i - 1]))
    return {"far": far_a.tolist(), "dir": dir_a.tolist(), "thresholds": ts, "auc": auc, "eer": eer,
            "n_genuine": int(g.size), "n_unknown": int(u.size), "rank1_errors": int((~ok).sum())}


# ============================================================ conformal check
def conformal_empirical_check(p_values: Sequence[float], alpha: float, bins: int = 10) -> Dict[str, Any]:
    """Empirical behaviour of conformal p-values on held-out UNKNOWN probes.

    Under exchangeability, P(p <= alpha) <= alpha for an unknown probe. This reports the observed
    share with a Wilson interval and a histogram. It is an empirical check, not a proof, and with
    several images per person the images are not independent.
    """
    p = np.asarray([v for v in p_values if v is not None], dtype=float)
    if p.size and (np.any(p <= 0) or np.any(p > 1)):
        raise ValueError("p-values must lie in (0, 1].")
    k = int(np.sum(p <= alpha))
    counts, edges = np.histogram(p, bins=bins, range=(0.0, 1.0)) if p.size else (np.zeros(bins, int), np.linspace(0, 1, bins + 1))
    return {"alpha": alpha, "share_p_le_alpha": rate(k, int(p.size)), "histogram_counts": counts.tolist(),
            "histogram_edges": [float(e) for e in edges], "n": int(p.size)}


# ================================================================ latency
def summary_stats(values: Iterable[Optional[float]]) -> Dict[str, Optional[float]]:
    v = np.asarray([x for x in values if x is not None and math.isfinite(x)], dtype=float)
    if v.size == 0:
        return {"n": 0, "mean": None, "median": None, "p95": None, "min": None, "max": None}
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
            "p95": float(np.percentile(v, 95)), "min": float(v.min()), "max": float(v.max())}
