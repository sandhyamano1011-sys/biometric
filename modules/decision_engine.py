"""Uncertainty-gated decision engine (Step 8).

The engine looks at the evidence for ONE frame and returns exactly one primary action:

    ACCEPT               The evidence meets every acceptance criterion.
    REJECT               The evidence is consistent with an unknown person (or, only
                         when no retries remain, the policy fails closed).
    ENHANCE_AND_RETRY    Image quality has a problem that Step 5 methods may address.
    CAPTURE_ANOTHER_FRAME More or better evidence is needed.

It only DECIDES. It does no image processing and no model inference. Other modules
produce the inputs (Step 4 quality, Step 6 open-set result, Step 7 conformal result),
and a later step runs the retries.

Decision flow (first matching rule wins; every check is recorded in `result.trace`)
    1. Validate inputs. Missing, invalid or self-contradicting evidence never leads to
       ACCEPT. It follows policy.on_missing_evidence (default: capture another frame).
    2. ACCEPT only if ALL hold: open-set KNOWN_CANDIDATE, similarity >=
       accept_min_similarity, margin over the runner-up >= accept_min_margin, conformal
       p <= alpha, image quality in accept_quality_categories, enough frames. The
       highest similarity alone is never enough.
    3. REJECT only if ALL hold: open-set UNKNOWN_CANDIDATE, conformal p >=
       reject_p_at_least, image quality in reject_quality_categories. Poor quality
       never produces REJECT by itself.
    4. Otherwise the evidence is inconclusive, conflicting or quality-limited:
         a. ENHANCE_AND_RETRY if quality has an addressable problem, the enhancement
            budget allows it, and its result could be compared with the calibration.
         b. CAPTURE_ANOTHER_FRAME if the frame budget allows it.
         c. If neither is possible, policy.on_retry_exhausted applies (default REJECT,
            labelled as a fail-closed "insufficient evidence" outcome, not as an
            unknown-person finding).

Meaning of the numbers
    - The conformal p-value (Step 7) is NOT the probability that an identity is genuine.
      A small p says the query is more similar to the gallery than most unknown
      people in the calibration set. It does not prove identity, and its guarantee is
      marginal and needs exchangeable, comparable data.
    - Large p means "no evidence against the unknown-person hypothesis". It is not proof
      that the person is unknown.
    - Enhancement may not improve recognition. Nothing here claims it will.
    - All thresholds are PROVISIONAL engineering choices unless config marks them
      STATISTICAL. None is validated, and no accuracy or error rate is implied.

Statistical safeguard
    Calibration (Step 7) used original face crops. A p-value computed from an enhanced
    image is not comparable with it. By default the engine therefore (a) does not
    recommend enhancement unless the calibration set was built on enhanced crops, and
    (b) does not use an enhanced-image p-value. See DecisionInput.

Logging
    DecisionLogger appends one JSON line per decision to data/decision_log.jsonl: action,
    reason, scores, quality category, retry counts, timestamp, policy version. It never
    logs images, embeddings or file paths. The candidate label is omitted unless you
    opt in.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import config
from modules.conformal_calibration import POOLED, QUALITY, CalibrationSet, ConformalResult
from modules.face_detection import Face, ImageInput, load_image
from modules.face_recognition import (
    EnrollmentDB,
    EnrollmentError,
    extract_embeddings,
    load_enrollment,
)
from modules.image_quality import (
    GOOD,
    MODERATE,
    POOR,
    QualityResult,
    assess_image_quality,
    crop_face_region,
)
from modules.open_set_recognition import (
    INSUFFICIENT_DATA,
    KNOWN_CANDIDATE,
    UNKNOWN_CANDIDATE,
    OpenSetResult,
    recognize_embedding,
)

logger = logging.getLogger(__name__)

# ---- primary actions
ACCEPT = "ACCEPT"
REJECT = "REJECT"
ENHANCE_AND_RETRY = "ENHANCE_AND_RETRY"
CAPTURE_ANOTHER_FRAME = "CAPTURE_ANOTHER_FRAME"
ACTIONS = (ACCEPT, REJECT, ENHANCE_AND_RETRY, CAPTURE_ANOTHER_FRAME)

# ---- evidence status
STRONG_EVIDENCE = "STRONG_EVIDENCE"                  # ACCEPT criteria met
UNKNOWN_PERSON_EVIDENCE = "UNKNOWN_PERSON_EVIDENCE"  # consistent with an unknown person
INCONCLUSIVE = "INCONCLUSIVE"                        # between the p-value limits
QUALITY_LIMITED = "QUALITY_LIMITED"                  # evidence leans one way, quality too low to rely on it
CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"        # inputs disagree or contradict each other
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"      # missing data, or no retries left
INVALID_INPUT = "INVALID_INPUT"                      # malformed inputs

QUALITY_CATEGORIES = (GOOD, MODERATE, POOR)
_SIM_TOL = 1e-4


class PolicyError(ValueError):
    """The decision policy is misconfigured (a programming/config error, not bad evidence)."""


# =================================================================== policy
@dataclass
class DecisionPolicy:
    """All tunable decision settings. Build with DecisionPolicy.from_config().

    Which values are statistical and which are provisional is documented in
    config.DECISION_POLICY_STATUS. None of the values is scientifically validated.
    """

    policy_version: str
    conformal_alpha: float  # STATISTICAL: significance level for "evidence against unknown"
    accept_min_similarity: float
    accept_min_margin: float
    accept_quality_categories: Tuple[str, ...]
    min_frames_for_accept: int
    reject_p_at_least: float
    reject_quality_categories: Tuple[str, ...]
    enhance_quality_categories: Tuple[str, ...]
    enhancement_retry_limit: int
    frame_retry_limit: int
    require_matching_calibration_for_enhanced_evidence: bool
    on_missing_evidence: str
    on_retry_exhausted: str

    @classmethod
    def from_config(cls, overrides: Optional[Dict[str, Any]] = None) -> "DecisionPolicy":
        """Policy from config.py, with optional per-call overrides. Validates the result."""
        values = dict(config.DECISION_POLICY)
        values["conformal_alpha"] = config.CONFORMAL["alpha"]
        if overrides:
            values.update(overrides)
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise PolicyError(f"Unknown policy setting(s): {sorted(unknown)}")
        for key in ("accept_quality_categories", "reject_quality_categories", "enhance_quality_categories"):
            if key in values:
                values[key] = tuple(values[key])
        try:
            policy = cls(**values)
        except TypeError as exc:
            raise PolicyError(f"Policy is incomplete: {exc}") from exc
        policy.validate()
        return policy

    def validate(self) -> None:
        def prob(name: str, value: float) -> None:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not (0 < value < 1):
                raise PolicyError(f"{name} must be a number strictly between 0 and 1, got {value!r}.")

        prob("conformal_alpha", self.conformal_alpha)
        if (
            isinstance(self.reject_p_at_least, bool)
            or not isinstance(self.reject_p_at_least, (int, float))
            or not (self.conformal_alpha < self.reject_p_at_least <= 1)
        ):
            raise PolicyError("reject_p_at_least must be greater than conformal_alpha and at most 1.")
        if not isinstance(self.accept_min_similarity, (int, float)) or not (-1 <= self.accept_min_similarity <= 1):
            raise PolicyError("accept_min_similarity must be within [-1, 1].")
        if not isinstance(self.accept_min_margin, (int, float)) or not (0 <= self.accept_min_margin <= 2):
            raise PolicyError("accept_min_margin must be within [0, 2].")
        for name in ("accept_quality_categories", "reject_quality_categories", "enhance_quality_categories"):
            cats = getattr(self, name)
            if not set(cats) <= set(QUALITY_CATEGORIES):
                raise PolicyError(f"{name} may only contain {QUALITY_CATEGORIES}, got {cats!r}.")
        if POOR in self.reject_quality_categories:
            raise PolicyError("reject_quality_categories must not include POOR: poor quality alone must never justify REJECT.")
        if not self.accept_quality_categories:
            raise PolicyError("accept_quality_categories must not be empty.")
        for name in ("enhancement_retry_limit", "frame_retry_limit"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise PolicyError(f"{name} must be an integer >= 0, got {v!r}.")
        if isinstance(self.min_frames_for_accept, bool) or not isinstance(self.min_frames_for_accept, int) or self.min_frames_for_accept < 1:
            raise PolicyError("min_frames_for_accept must be an integer >= 1.")
        for name in ("on_missing_evidence", "on_retry_exhausted"):
            if getattr(self, name) not in (REJECT, CAPTURE_ANOTHER_FRAME):
                raise PolicyError(f"{name} must be '{REJECT}' or '{CAPTURE_ANOTHER_FRAME}'.")
        if not isinstance(self.require_matching_calibration_for_enhanced_evidence, bool):
            raise PolicyError("require_matching_calibration_for_enhanced_evidence must be True or False.")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for key, value in d.items():
            if isinstance(value, tuple):
                d[key] = list(value)
        return d


# ==================================================================== input
@dataclass
class RetryState:
    """How many retries have been used so far. The caller (Step 9) keeps this.

    enhancement_retries_used counts enhancement attempts on the CURRENT frame.
    frame_retries_used counts extra frames captured after the first.
    """

    enhancement_retries_used: int = 0
    frame_retries_used: int = 0


@dataclass
class DecisionInput:
    """Evidence for one decision. Every field except the retry state may be None.

    Attributes:
        open_set: Step 6 result (wraps Step 3 similarity scores).
        conformal: Step 7 result (p-value). Not a probability of identity.
        quality: Step 4 measurements of the query face crop.
        enhancement: Optional Step 5 result, if enhancement was already tried.
        retry: Retry counters.
        num_frames: Number of frames the evidence represents (Step 9 can fuse frames).
        evidence_from_enhanced_image: True if the open-set and conformal results were
            computed from an ENHANCED crop.
        calibration_built_on_enhanced: True only if the Step 7 calibration set was built
            from enhanced crops processed the same way.
        resource_allows_retry: Set False by a resource monitor (a later step) to forbid
            further retries. Nothing here measures resources.
        enhanced_calibration_available: True if a SEPARATE calibration set built on enhanced crops
            exists, so an enhanced retry could be judged against comparable scores. None (default)
            means "same as calibration_built_on_enhanced", which keeps the Step 8 behaviour.
    """

    open_set: Optional[OpenSetResult] = None
    conformal: Optional[ConformalResult] = None
    quality: Optional[QualityResult] = None
    enhancement: Optional[Any] = None
    retry: RetryState = field(default_factory=RetryState)
    num_frames: int = 1
    evidence_from_enhanced_image: bool = False
    calibration_built_on_enhanced: bool = False
    resource_allows_retry: bool = True
    enhanced_calibration_available: Optional[bool] = None


# =================================================================== result
@dataclass
class DecisionResult:
    """The engine's answer. `action` is exactly one of ACTIONS.

    Attributes:
        action: ACCEPT, REJECT, ENHANCE_AND_RETRY or CAPTURE_ANOTHER_FRAME.
        evidence_status: How strong and consistent the evidence is (see module constants).
        reason_code / reason: Machine-readable and plain-language explanation. The
            text never contains the candidate label.
        recommended_next_action: What the caller should do next.
        candidate: Best candidate label, only when the open-set result was valid.
            A candidate is not an identity claim unless action is ACCEPT.
        similarity: Best cosine similarity (Step 3/6), if valid.
        p_value: Conformal p-value, if valid. NOT the probability of being genuine.
        quality_category: Step 4 category, if available.
        policy: Snapshot of the policy used (including its version).
        trace: Ordered list of checks performed, for audit.
        suggested_enhancements: Step 5 methods that may address the quality problems.
        unaddressable_problems: Quality problems enhancement cannot fix.
        retry_budget_exhausted: True if no further retry was possible.
        rejected_for_unknown_person_evidence: True only for a genuine unknown-person REJECT.
    """

    action: str
    evidence_status: str
    reason_code: str
    reason: str
    recommended_next_action: str
    candidate: Optional[str] = None
    similarity: Optional[float] = None
    p_value: Optional[float] = None
    n_calibration: Optional[int] = None
    conformal_mode: Optional[str] = None
    quality_category: Optional[str] = None
    enhancement_retries_used: int = 0
    frame_retries_used: int = 0
    retry_budget_exhausted: bool = False
    rejected_for_unknown_person_evidence: bool = False
    suggested_enhancements: List[str] = field(default_factory=list)
    unaddressable_problems: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    trace: List[str] = field(default_factory=list)
    policy: Dict[str, Any] = field(default_factory=dict)
    provisional: bool = True
    p_value_note: str = (
        "The conformal p-value is not the probability that the person is genuine, and it does not prove identity."
    )

    def __post_init__(self) -> None:
        if self.action not in ACTIONS:
            raise ValueError(f"Invalid action {self.action!r}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def advance_retry_state(state: RetryState, result: DecisionResult) -> RetryState:
    """Counters to use for the NEXT decision after acting on `result` (interface for Step 9).

    ENHANCE_AND_RETRY uses one enhancement attempt on the same frame.
    CAPTURE_ANOTHER_FRAME uses one extra frame and resets the per-frame enhancement count.
    ACCEPT and REJECT are final and leave the counters unchanged.
    """
    if result.action == ENHANCE_AND_RETRY:
        return RetryState(state.enhancement_retries_used + 1, state.frame_retries_used)
    if result.action == CAPTURE_ANOTHER_FRAME:
        return RetryState(0, state.frame_retries_used + 1)
    return RetryState(state.enhancement_retries_used, state.frame_retries_used)


# ================================================================ quality helpers
def addressable_quality_problems(quality: QualityResult) -> Tuple[List[str], List[str]]:
    """Which quality problems the Step 5 methods may address, from measurements only.

    Mirrors the Step 5 selection rules (config.ENHANCEMENT) without touching any image.
    Noise is not measured by Step 4, so it is not considered here.

    Returns:
        (suggested method names, problems that enhancement cannot fix).
    """
    enabled = set(config.ENHANCEMENT["enabled_methods"])
    act = set(config.ENHANCEMENT["act_on_levels"])
    detail_ok = min(quality.width, quality.height) >= config.ENHANCEMENT["min_side_for_detail_px"]
    methods: List[str] = []
    unfixable: List[str] = []
    if quality.brightness_level in act:
        (methods if "gamma" in enabled else unfixable).append("gamma" if "gamma" in enabled else "brightness")
    if quality.contrast_status in act:
        (methods if "clahe" in enabled else unfixable).append("clahe" if "clahe" in enabled else "contrast")
    if quality.blur_status in act:
        if "sharpen" in enabled and detail_ok:
            methods.append("sharpen")
        else:
            unfixable.append("blur (crop too small or sharpening disabled)")
    if quality.resolution_status in ("SMALL", "TOO_SMALL"):
        unfixable.append("low resolution (no super-resolution is used)")
    return methods, unfixable


# ================================================================ validation
@dataclass
class _Checked:
    """Validated evidence extracted from DecisionInput."""

    candidate: Optional[str] = None
    similarity: Optional[float] = None
    margin: Optional[float] = None
    os_outcome: Optional[str] = None
    p_value: Optional[float] = None
    n_cal: Optional[int] = None
    conformal_mode: Optional[str] = None
    quality_category: Optional[str] = None
    missing: List[str] = field(default_factory=list)       # evidence not provided
    invalid: List[str] = field(default_factory=list)       # malformed values
    contradictions: List[str] = field(default_factory=list)  # inputs that disagree with themselves


def _finite_number(x: Any) -> bool:
    return isinstance(x, (int, float, np.floating, np.integer)) and not isinstance(x, bool) and math.isfinite(float(x))


def _check_open_set(os_: Any, c: _Checked) -> None:
    if os_ is None:
        c.missing.append("open-set recognition result")
        return
    outcome = getattr(os_, "outcome", None)
    if outcome not in (KNOWN_CANDIDATE, UNKNOWN_CANDIDATE, INSUFFICIENT_DATA):
        c.invalid.append(f"open-set outcome {outcome!r} is not recognised")
        return
    c.os_outcome = outcome
    if outcome == INSUFFICIENT_DATA:
        c.missing.append("a usable open-set comparison (no valid query embedding or gallery)")
        if getattr(os_, "best_candidate", None) is not None or getattr(os_, "best_score", None) is not None:
            c.contradictions.append("open-set outcome is INSUFFICIENT_DATA but a candidate or score is present")
        return

    score = getattr(os_, "best_score", None)
    if not _finite_number(score) or not (-1 - _SIM_TOL <= float(score) <= 1 + _SIM_TOL):
        c.invalid.append(f"similarity score {score!r} is not a finite number within [-1, 1]")
        return
    c.similarity = float(min(1.0, max(-1.0, float(score))))
    cand = getattr(os_, "best_candidate", None)
    if not isinstance(cand, str) or not cand.strip():
        c.invalid.append("best candidate label is missing or blank")
        return
    c.candidate = cand

    threshold = getattr(os_, "threshold", None)
    if _finite_number(threshold):
        if outcome == KNOWN_CANDIDATE and c.similarity < float(threshold) - 1e-9:
            c.contradictions.append("open-set says KNOWN_CANDIDATE but the similarity is below its own threshold")
        if outcome == UNKNOWN_CANDIDATE and c.similarity >= float(threshold) + 1e-9:
            c.contradictions.append("open-set says UNKNOWN_CANDIDATE but the similarity is at or above its own threshold")

    cands = getattr(os_, "candidates", None) or []
    if cands:
        scores = [getattr(x, "score", None) for x in cands]
        if not all(_finite_number(s) for s in scores):
            c.invalid.append("a candidate score is not a finite number")
            return
        if abs(float(scores[0]) - c.similarity) > 1e-6 or getattr(cands[0], "label", None) != cand:
            c.contradictions.append("best candidate does not match the top of the candidate list")
        if any(float(a) < float(b) - 1e-9 for a, b in zip(scores, scores[1:])):
            c.contradictions.append("candidate scores are not sorted from highest to lowest")
        if len(scores) >= 2:
            c.margin = float(scores[0]) - float(scores[1])


def _check_conformal(cf: Any, c: _Checked) -> None:
    if cf is None:
        c.missing.append("conformal calibration result")
        return
    p = getattr(cf, "p_value", None)
    error = getattr(cf, "error", None)
    if p is None or error is not None:
        c.missing.append(f"a conformal p-value ({error or 'not computed'})")
        return
    if not _finite_number(p) or not (0.0 < float(p) <= 1.0):
        c.invalid.append(f"p-value {p!r} is not a number in (0, 1]")
        return
    n = getattr(cf, "n_calibration", None)
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        c.invalid.append(f"calibration sample count {n!r} is not a positive integer")
        return
    if not getattr(cf, "sufficient", False):
        c.missing.append("a sufficiently large calibration set")
        return
    if float(p) < 1.0 / (int(n) + 1) - 1e-9:
        c.contradictions.append("p-value is smaller than the smallest value possible for this calibration size")
        return
    c.p_value, c.n_cal, c.conformal_mode = float(p), int(n), getattr(cf, "mode", None)


def _check_quality(q: Any, c: _Checked) -> None:
    if q is None:
        c.missing.append("image-quality assessment")
        return
    if getattr(q, "error", None) is not None or getattr(q, "category", None) is None:
        c.missing.append(f"a valid image-quality assessment ({getattr(q, 'error', None) or 'no category'})")
        return
    if q.category not in QUALITY_CATEGORIES:
        c.invalid.append(f"quality category {q.category!r} is not recognised")
        return
    c.quality_category = q.category


def _valid_count(x: Any) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool) and x >= 0


# ================================================================== the engine
def decide(
    inp: DecisionInput,
    policy: Optional[DecisionPolicy] = None,
    decision_logger: Optional["DecisionLogger"] = None,
) -> DecisionResult:
    """Return exactly one action for the given evidence. Never raises for bad evidence.

    Args:
        inp: Evidence for one frame (see DecisionInput).
        policy: Policy to use (default: DecisionPolicy.from_config()).
        decision_logger: Optional logger. A failed log write never changes the decision.

    Raises:
        PolicyError: Only if the policy itself is misconfigured.
    """
    pol = policy or DecisionPolicy.from_config()
    pol.validate()
    try:
        result = _decide(inp, pol)
    except Exception as exc:  # last-resort safety net: never ACCEPT on an internal error
        logger.exception("Decision engine failed")
        result = _fallback(
            pol, _Checked(), INVALID_INPUT, "CAPTURE_INVALID_INPUT",
            f"The evidence could not be processed ({type(exc).__name__}).", [f"internal error: {exc}"],
            frame_left=0, enh_state=(0, 0),
        )
    if decision_logger is not None:
        decision_logger.log(result)
    return result


def _decide(inp: DecisionInput, pol: DecisionPolicy) -> DecisionResult:
    trace: List[str] = []
    if not isinstance(inp, DecisionInput):
        raise TypeError("inp must be a DecisionInput")

    c = _Checked()
    _check_open_set(inp.open_set, c)
    _check_conformal(inp.conformal, c)
    _check_quality(inp.quality, c)

    # --- retry budgets (invalid counters are treated as "no retries left")
    retry = inp.retry if isinstance(inp.retry, RetryState) else None
    counters_ok = retry is not None and _valid_count(retry.enhancement_retries_used) and _valid_count(retry.frame_retries_used)
    if not counters_ok:
        c.invalid.append("retry counters are missing or not non-negative integers")
        enh_used, frame_used = pol.enhancement_retry_limit, pol.frame_retry_limit
    else:
        enh_used, frame_used = int(retry.enhancement_retries_used), int(retry.frame_retries_used)
    if not isinstance(inp.num_frames, (int, np.integer)) or isinstance(inp.num_frames, bool) or inp.num_frames < 1:
        c.invalid.append("num_frames must be an integer >= 1")
    enh_left = max(0, pol.enhancement_retry_limit - enh_used) if inp.resource_allows_retry else 0
    frame_left = max(0, pol.frame_retry_limit - frame_used) if inp.resource_allows_retry else 0
    trace.append(f"retry budget: enhancement {enh_left} left, frames {frame_left} left"
                 + ("" if inp.resource_allows_retry else " (resources do not allow retries)"))

    # --- 1. validation
    trace.append(f"evidence: open-set={c.os_outcome}, p={'yes' if c.p_value is not None else 'no'}, quality={c.quality_category}")
    if c.invalid:
        return _fallback(pol, c, INVALID_INPUT, "CAPTURE_INVALID_INPUT",
                         "Some inputs are invalid: " + "; ".join(c.invalid) + ".", trace,
                         frame_left, (enh_used, frame_used), inp=inp)
    if c.contradictions:
        return _fallback(pol, c, CONFLICTING_EVIDENCE, "CAPTURE_CONTRADICTORY_INPUT",
                         "The inputs contradict each other: " + "; ".join(c.contradictions) + ".", trace,
                         frame_left, (enh_used, frame_used), inp=inp)
    if c.missing:
        return _fallback(pol, c, INSUFFICIENT_EVIDENCE, "CAPTURE_MISSING_EVIDENCE",
                         "Required evidence is missing: " + "; ".join(c.missing) + ". No identity decision can be made.",
                         trace, frame_left, (enh_used, frame_used), inp=inp)

    # --- comparability of the conformal evidence with the calibration set
    if inp.evidence_from_enhanced_image != inp.calibration_built_on_enhanced and pol.require_matching_calibration_for_enhanced_evidence:
        what = "enhanced" if inp.evidence_from_enhanced_image else "original"
        trace.append("conformal evidence not comparable with calibration preprocessing")
        c.p_value = None  # do not use it
        return _fallback(
            pol, c, INSUFFICIENT_EVIDENCE, "CAPTURE_CALIBRATION_NOT_COMPARABLE",
            f"The p-value comes from {what} images but the calibration set was built on "
            f"{'enhanced' if inp.calibration_built_on_enhanced else 'original'} images, so it is not comparable.",
            trace, frame_left, (enh_used, frame_used), inp=inp,
        )

    p, sim, cat = c.p_value, c.similarity, c.quality_category
    alpha = pol.conformal_alpha
    sim_ok = c.os_outcome == KNOWN_CANDIDATE and sim >= pol.accept_min_similarity
    margin_ok = c.margin is None or c.margin >= pol.accept_min_margin
    p_strong = p <= alpha
    p_unknown_like = p >= pol.reject_p_at_least
    trace.append(f"similarity {sim:.4f} (min {pol.accept_min_similarity}), margin "
                 f"{'n/a' if c.margin is None else f'{c.margin:.4f}'} (min {pol.accept_min_margin}), "
                 f"p {p:.4f} (alpha {alpha}, reject at >= {pol.reject_p_at_least})")

    # --- 2. disagreement between recognition and conformal evidence
    if c.os_outcome == KNOWN_CANDIDATE and p_unknown_like:
        return _fallback(pol, c, CONFLICTING_EVIDENCE, "CAPTURE_CONFLICTING_EVIDENCE",
                         "The similarity looks like a match but the conformal p-value says the query is no "
                         "more similar than typical unknown people.", trace, frame_left, (enh_used, frame_used), inp=inp)
    if c.os_outcome == UNKNOWN_CANDIDATE and p_strong:
        return _fallback(pol, c, CONFLICTING_EVIDENCE, "CAPTURE_CONFLICTING_EVIDENCE",
                         "The conformal p-value says the query is unusually similar to the gallery, but the "
                         "open-set similarity criterion is not met.", trace, frame_left, (enh_used, frame_used), inp=inp)

    # --- 3. ACCEPT
    if sim_ok and margin_ok and p_strong:
        if cat not in pol.accept_quality_categories:
            return _fallback(pol, c, QUALITY_LIMITED, "CAPTURE_QUALITY_TOO_LOW_TO_ACCEPT",
                             f"Similarity and p-value look favourable, but image quality is {cat}, which the policy "
                             f"does not accept for ACCEPT (needs one of {list(pol.accept_quality_categories)}).",
                             trace, frame_left, (enh_used, frame_used), inp=inp)
        if inp.num_frames < pol.min_frames_for_accept:
            return _fallback(pol, c, INSUFFICIENT_EVIDENCE, "CAPTURE_MORE_FRAMES_NEEDED",
                             f"Evidence from {inp.num_frames} frame(s); the policy needs at least "
                             f"{pol.min_frames_for_accept}.", trace, frame_left, (enh_used, frame_used), inp=inp)
        trace.append("ACCEPT criteria all met")
        return _result(
            pol, c, ACCEPT, STRONG_EVIDENCE, "ACCEPT_EVIDENCE_MET",
            f"All acceptance criteria are met: similarity {sim:.3f} >= {pol.accept_min_similarity}, the candidate "
            f"leads the runner-up by the required margin, conformal p-value {p:.4f} <= alpha {alpha}, "
            f"image quality {cat}. This is a provisional policy outcome, not proof of identity.",
            "Treat the candidate as provisionally accepted under this policy.", trace, enh_used, frame_used, inp,
        )
    if c.os_outcome == KNOWN_CANDIDATE and sim_ok and not margin_ok:
        trace.append("ambiguous: margin to runner-up too small")
        return _fallback(pol, c, CONFLICTING_EVIDENCE, "CAPTURE_AMBIGUOUS_CANDIDATES",
                         f"The best candidate leads the runner-up by only {c.margin:.3f} (needs {pol.accept_min_margin}). "
                         "The highest similarity alone is not enough.", trace, frame_left, (enh_used, frame_used), inp=inp)

    # --- 4. REJECT as unknown-person evidence
    if c.os_outcome == UNKNOWN_CANDIDATE and p_unknown_like:
        if cat in pol.reject_quality_categories:
            trace.append("REJECT criteria all met")
            return _result(
                pol, c, REJECT, UNKNOWN_PERSON_EVIDENCE, "REJECT_UNKNOWN_EVIDENCE",
                f"Similarity {sim:.3f} is below the match criterion and the conformal p-value {p:.4f} >= "
                f"{pol.reject_p_at_least}, at image quality {cat}. The evidence is consistent with an unknown "
                "person. This does not prove the person is unknown.",
                "Do not grant an identity. No identity claim is made.", trace, enh_used, frame_used, inp,
                rejected_unknown=True,
            )
        return _fallback(pol, c, QUALITY_LIMITED, "CAPTURE_QUALITY_TOO_LOW_TO_REJECT",
                         f"The evidence looks unknown-like, but image quality is {cat}, so it is not relied on "
                         "(a poor image can lower the similarity of an enrolled person).",
                         trace, frame_left, (enh_used, frame_used), inp=inp)

    # --- 5. everything else is inconclusive
    return _fallback(pol, c, INCONCLUSIVE, "CAPTURE_INCONCLUSIVE",
                     f"The evidence is inconclusive: similarity {sim:.3f}, p-value {p:.4f} lies between alpha "
                     f"{alpha} and {pol.reject_p_at_least}.", trace, frame_left, (enh_used, frame_used), inp=inp)


# ----------------------------------------------------------------- builders
def _base_fields(pol: DecisionPolicy, c: _Checked, inp: Optional[DecisionInput], used: Tuple[int, int]) -> Dict[str, Any]:
    return dict(
        candidate=c.candidate,
        similarity=c.similarity,
        p_value=c.p_value,
        n_calibration=c.n_cal,
        conformal_mode=c.conformal_mode,
        quality_category=c.quality_category,
        enhancement_retries_used=used[0],
        frame_retries_used=used[1],
        policy=pol.to_dict(),
    )


def _result(pol, c, action, status, code, reason, next_action, trace, enh_used, frame_used, inp, rejected_unknown=False, **extra):
    return DecisionResult(
        action=action, evidence_status=status, reason_code=code, reason=reason,
        recommended_next_action=next_action, trace=trace,
        rejected_for_unknown_person_evidence=rejected_unknown,
        warnings=["Thresholds are provisional and not validated."],
        **_base_fields(pol, c, inp, (enh_used, frame_used)), **extra,
    )


def _enhanced_calibration_ready(inp: Optional[DecisionInput]) -> bool:
    """Whether an enhanced retry could be compared with a calibration set built on enhanced crops."""
    if inp is None:
        return True
    flag = getattr(inp, "enhanced_calibration_available", None)
    return bool(inp.calibration_built_on_enhanced if flag is None else flag)


def _fallback(
    pol: DecisionPolicy,
    c: _Checked,
    status: str,
    code: str,
    reason: str,
    trace: List[str],
    frame_left: int,
    enh_state: Tuple[int, int],
    inp: Optional[DecisionInput] = None,
    allow_enhance: bool = True,
) -> DecisionResult:
    """Choose a retry action (or the configured stop behaviour) when ACCEPT/REJECT is not justified."""
    enh_used, frame_used = enh_state
    base = _base_fields(pol, c, inp, enh_state)
    warnings = ["Thresholds are provisional and not validated."]
    methods: List[str] = []
    unfixable: List[str] = []
    needs: List[str] = []

    # Missing-data policy: fail closed immediately if so configured.
    if pol.on_missing_evidence == REJECT and (c.missing or c.invalid or c.contradictions):
        trace.append("on_missing_evidence=REJECT")
        return DecisionResult(
            action=REJECT, evidence_status=status, reason_code="REJECT_MISSING_EVIDENCE_POLICY",
            reason=reason + " Policy fails closed on missing or invalid evidence. This is not an unknown-person finding.",
            recommended_next_action="Do not grant an identity. Fix the missing or invalid input and run again.",
            trace=trace, warnings=warnings, **base,
        )

    # Quality-driven options
    quality_obj = getattr(inp, "quality", None) if inp is not None else None
    quality_known = c.quality_category is not None and isinstance(quality_obj, QualityResult) and quality_obj.ok
    if quality_known:
        methods, unfixable = addressable_quality_problems(quality_obj)

    enhance_ok = (
        allow_enhance
        and quality_known
        and c.quality_category in pol.enhance_quality_categories
        and bool(methods)
        and (pol.enhancement_retry_limit - enh_used) > 0
        and (inp is None or inp.resource_allows_retry)
        and not c.missing and not c.invalid and not c.contradictions
        and (_enhanced_calibration_ready(inp) or not pol.require_matching_calibration_for_enhanced_evidence)
    )
    if (
        quality_known
        and methods
        and not enhance_ok
        and allow_enhance
        and not _enhanced_calibration_ready(inp)
        and pol.require_matching_calibration_for_enhanced_evidence
        and c.quality_category in pol.enhance_quality_categories
    ):
        warnings.append(
            "Enhancement was not recommended because the calibration set was not built on enhanced images, "
            "so an enhanced-image p-value would not be comparable."
        )

    if enhance_ok:
        trace.append(f"enhancement available: {methods}")
        return DecisionResult(
            action=ENHANCE_AND_RETRY, evidence_status=status if status != INCONCLUSIVE else QUALITY_LIMITED,
            reason_code="ENHANCE_QUALITY_ADDRESSABLE",
            reason=(reason + f" Image quality is {c.quality_category} with problems that {methods} may address. "
                    "Enhancement may not improve recognition."),
            recommended_next_action=(
                "Run Step 5 enhancement on this same crop, repeat Steps 3-7, and call decide() again with "
                "evidence_from_enhanced_image=True and enhancement_retries_used + 1."),
            trace=trace, suggested_enhancements=methods, unaddressable_problems=unfixable, warnings=warnings, **base,
        )

    if frame_left > 0:
        if methods and not enhance_ok:
            needs.append("enhancement is not used here, so a better frame is needed")
        if unfixable:
            needs.append("fix what enhancement cannot: " + "; ".join(unfixable))
        elif c.quality_category in (MODERATE, POOR):
            needs.append("a sharper, better-lit, higher-resolution frame")
        if status == CONFLICTING_EVIDENCE:
            needs.append("another independent frame to resolve the disagreement")
        if c.missing:
            needs.append("the missing evidence listed above")
        if not needs:
            needs.append("another frame to add evidence")
        trace.append("capture another frame")
        return DecisionResult(
            action=CAPTURE_ANOTHER_FRAME, evidence_status=status, reason_code=code,
            reason=reason + " Needed: " + "; ".join(needs) + ".",
            recommended_next_action="Capture a new frame, repeat Steps 2-7, and call decide() again with frame_retries_used + 1.",
            trace=trace, suggested_enhancements=methods, unaddressable_problems=unfixable, warnings=warnings, **base,
        )

    # No retry is possible.
    trace.append("no retries left")
    base["frame_retries_used"] = frame_used
    if pol.on_retry_exhausted == REJECT:
        return DecisionResult(
            action=REJECT, evidence_status=INSUFFICIENT_EVIDENCE, reason_code="REJECT_RETRY_LIMIT_FAIL_CLOSED",
            reason=(reason + " No retries are left, so the policy fails closed. This is NOT an unknown-person "
                    "finding and not a verdict on the person."),
            recommended_next_action="Do not grant an identity. Escalate for another attempt or manual review.",
            retry_budget_exhausted=True, trace=trace, suggested_enhancements=methods,
            unaddressable_problems=unfixable, warnings=warnings, **base,
        )
    warnings.append("Retry limit reached: the caller must stop capturing.")
    return DecisionResult(
        action=CAPTURE_ANOTHER_FRAME, evidence_status=INSUFFICIENT_EVIDENCE, reason_code="CAPTURE_RETRY_LIMIT_REACHED",
        reason=reason + " The retry limit has been reached, but the policy does not allow a final REJECT.",
        recommended_next_action="Stop automatic retries and escalate (manual review).",
        retry_budget_exhausted=True, trace=trace, suggested_enhancements=methods,
        unaddressable_problems=unfixable, warnings=warnings, **base,
    )


# ============================================================== decision log
class DecisionLogger:
    """Append-only local JSON-lines log of decisions.

    Each line holds: timestamp (UTC), policy version, action, reason code and text,
    evidence status, similarity, p-value, calibration size, quality category, retry
    counts. It never holds images, embeddings, file paths or the candidate label (unless
    log_candidate=True). A failed write returns False and never affects the decision.
    """

    def __init__(
        self,
        path: Optional[Path] = None,
        log_candidate: bool = False,
        clock: Optional[Callable[[], datetime]] = None,
    ) -> None:
        self.path = Path(path or config.DECISION_LOG_FILE)
        self.log_candidate = log_candidate
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def record_for(self, result: DecisionResult) -> Dict[str, Any]:
        rec = {
            "timestamp": self._clock().isoformat(),
            "policy_version": result.policy.get("policy_version"),
            "action": result.action,
            "evidence_status": result.evidence_status,
            "reason_code": result.reason_code,
            "reason": result.reason,
            "similarity": result.similarity,
            "p_value": result.p_value,
            "n_calibration": result.n_calibration,
            "conformal_mode": result.conformal_mode,
            "quality_category": result.quality_category,
            "enhancement_retries_used": result.enhancement_retries_used,
            "frame_retries_used": result.frame_retries_used,
            "retry_budget_exhausted": result.retry_budget_exhausted,
        }
        if self.log_candidate:
            rec["candidate"] = result.candidate
        return rec

    def log(self, result: DecisionResult) -> bool:
        """Append one record. Returns True if it was written."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(self.record_for(result), sort_keys=True, allow_nan=False)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            return True
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("Decision log write failed: %s", exc)
            return False

    def read_all(self) -> List[Dict[str, Any]]:
        """Read back all valid records (skips corrupt lines)."""
        if not self.path.is_file():
            return []
        out = []
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
        return out


# ============================================================ pipeline glue
def decide_for_image(
    image: ImageInput,
    calibration: CalibrationSet,
    enrollment: Optional[EnrollmentDB] = None,
    model=None,
    detector=None,
    mode: str = POOLED,
    retry: Optional[RetryState] = None,
    policy: Optional[DecisionPolicy] = None,
    decision_logger: Optional[DecisionLogger] = None,
) -> Tuple[List[Tuple[Face, DecisionResult]], Optional[str]]:
    """Run Steps 2-7 once on an image (original crops, no enhancement) and decide per face.

    This is only glue: the decision itself is made by decide(). Enhancement and
    multi-frame evidence are handled by later steps, which call decide() again.

    Returns:
        (list of (face, DecisionResult), error). An image-level error returns ([], message).
    """
    emb = extract_embeddings(image, model=model, detector=detector)
    if not emb.ok:
        return [], emb.error
    try:
        gallery = enrollment if enrollment is not None else load_enrollment()
        pil = load_image(image)
    except (EnrollmentError, FileNotFoundError, ValueError) as exc:
        return [], str(exc)

    out = []
    for face, vec in zip(emb.faces, emb.embeddings):
        crop = crop_face_region(pil, face)
        quality = assess_image_quality(crop, color_order="RGB") if crop is not None else None
        category = quality.category if quality is not None and quality.ok else None
        inp = DecisionInput(
            open_set=recognize_embedding(vec, enrollment=gallery, quality_category=category),
            conformal=calibration.evaluate_embedding(vec, gallery, mode, category),
            quality=quality,
            retry=retry or RetryState(),
        )
        out.append((face, decide(inp, policy, decision_logger)))
    return out, None


# --------------------------------------------------------------------- CLI
def _print_policy(pol: DecisionPolicy) -> None:
    print(f"Decision policy {pol.policy_version}  (ALL values provisional unless marked STATISTICAL)")
    for key, value in pol.to_dict().items():
        print(f"  {key}: {value}")
    print("Parameter status:")
    for key, status in config.DECISION_POLICY_STATUS.items():
        print(f"  {key}: {status}")


def _print_decision(res: DecisionResult) -> None:
    print(f"  ACTION: {res.action}   (evidence: {res.evidence_status}, provisional)")
    print(f"  Reason: {res.reason}")
    print(f"  Next: {res.recommended_next_action}")
    print(f"  similarity={res.similarity}  p={res.p_value}  quality={res.quality_category}  "
          f"enhancement retries={res.enhancement_retries_used}  frame retries={res.frame_retries_used}")
    for w in res.warnings:
        print(f"  Warning: {w}")
    print(f"  {res.p_value_note}")


if __name__ == "__main__":
    import argparse

    from modules.conformal_calibration import CalibrationError, load_calibration

    parser = argparse.ArgumentParser(description="Uncertainty-gated decision engine (local, CPU).")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("policy", help="Show the active decision policy")
    p_dec = sub.add_parser("decide", help="Decide for each face in an image (original crop, one attempt)")
    p_dec.add_argument("image_path")
    p_dec.add_argument("--mode", choices=[POOLED, QUALITY], default=POOLED)
    p_dec.add_argument("--enhancement-retries-used", type=int, default=0)
    p_dec.add_argument("--frame-retries-used", type=int, default=0)
    p_dec.add_argument("--no-log", action="store_true", help="Do not write to data\\decision_log.jsonl")
    sub.add_parser("log", help="Show the stored decision log")
    args = parser.parse_args()

    try:
        if args.command == "policy":
            _print_policy(DecisionPolicy.from_config())
        elif args.command == "log":
            records = DecisionLogger().read_all()
            print(f"{len(records)} logged decision(s)")
            for r in records:
                print(f"  {r['timestamp']}  {r['action']}  {r['reason_code']}  p={r['p_value']}  quality={r['quality_category']}")
        else:
            faces, err = decide_for_image(
                args.image_path,
                load_calibration(),
                mode=args.mode,
                retry=RetryState(args.enhancement_retries_used, args.frame_retries_used),
                decision_logger=None if args.no_log else DecisionLogger(),
            )
            if err:
                print(f"Error: {err}")
            for n, (face, res) in enumerate(faces, 1):
                print(f"Face {n}:")
                _print_decision(res)
    except (CalibrationError, EnrollmentError, PolicyError) as exc:
        print(f"Error: {exc}")
