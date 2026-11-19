"""Sequential evidence collection (Step 9).

A session processes face frames ONE AT A TIME. After each frame it updates the
accumulated evidence, hands that evidence to the Step 8 decision engine, and stops as
soon as the engine reaches a terminal action or the frame budget is used up.

Flow for each frame
    1. Record the frame (raw Step 4/6/7 results are kept, never pixels).
    2. Decide whether the frame is usable. Unusable frames (no face, malformed results,
       duplicate frame id, ...) are recorded, counted against the frame budget, and left
       out of the evidence.
    3. Aggregate the most recent usable frames (see WeakestLinkAggregator).
    4. Call decision_engine.decide() on the aggregated evidence.
    5. Apply the cross-frame safeguards (below), then check the stopping rules.

Aggregation: the baseline is "weakest link over a recent window"
    - Candidate consistency: the recent usable frames must agree on one claim: the same
      enrolled candidate (frames whose open-set result is KNOWN_CANDIDATE) or "no match"
      (UNKNOWN_CANDIDATE). The share that agrees must reach min_candidate_consistency.
    - The evidence given to the engine is the WEAKEST frame of the window on each axis:
      the frame with the least similarity/margin slack, the LARGEST p-value when the
      claim is a match (the smallest when the claim is "unknown"), and the worst image
      quality. Each of these is a real per-frame object, not a new number.
    - ACCEPT therefore needs every frame in the window to pass the engine's criteria,
      and it needs at least min_valid_frames usable frames.
    - Similarity trend (slope per frame) and statistics are reported for analysis only.
      They never drive a decision.

What this deliberately does NOT do
    - It never multiplies p-values, never applies Fisher's or Stouffer's method, and never
      sums evidence over frames. Those need independent p-values. Adjacent video frames
      of one person are strongly correlated, so more frames are NOT more independent
      evidence, and frames are never added to the calibration set.
    - The number of frames only gates how many must agree. Repeating the same frame
      does not shrink the aggregated p-value (it is always the p-value of ONE frame).
    - It does not implement SPRT or any sequential probability test. No formal sequential
      error guarantee is claimed. The conformal p-value of each frame keeps its own
      limited, marginal meaning (see conformal_calibration.py). The weakest-link rule is
      conservative compared with a single frame, but selection and stopping effects,
      correlated frames and distribution shift mean no error rate is promised here.
    - The aggregation method can be replaced: pass any object with a `name` and an
      `aggregate(records, policy, settings)` method returning AggregatedEvidence.

Local logging: one JSON line per finished session in data/sequential_evidence_log.jsonl
with compact per-frame summaries. No images, no embeddings, no paths. Candidate labels
are omitted unless log_candidate is enabled.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import config
from modules.conformal_calibration import POOLED, QUALITY, CalibrationSet, ConformalResult
from modules.decision_engine import (
    ACCEPT,
    ACTIONS,
    CAPTURE_ANOTHER_FRAME,
    CONFLICTING_EVIDENCE,
    ENHANCE_AND_RETRY,
    INSUFFICIENT_EVIDENCE,
    INVALID_INPUT,
    REJECT,
    DecisionInput,
    DecisionLogger,
    DecisionPolicy,
    DecisionResult,
    RetryState,
    decide,
)
from modules.face_detection import Face, ImageInput, load_image
from modules.face_recognition import EnrollmentDB, EnrollmentError, extract_embeddings, load_enrollment
from modules.image_quality import GOOD, MODERATE, POOR, QualityResult, assess_image_quality, crop_face_region
from modules.open_set_recognition import (
    INSUFFICIENT_DATA,
    KNOWN_CANDIDATE,
    UNKNOWN_CANDIDATE,
    OpenSetResult,
    recognize_embedding,
)

logger = logging.getLogger(__name__)

CORRELATION_CAUTION = (
    "Adjacent frames are correlated. They are not independent samples: p-values are never multiplied or "
    "pooled, repeated frames do not shrink the p-value, and frames are never added to the calibration set."
)
NO_MATCH = "<no match>"  # internal claim token for UNKNOWN_CANDIDATE frames (never a real label)
_QUALITY_RANK = {GOOD: 0, MODERATE: 1, POOR: 2}

STOP_TERMINAL = "TERMINAL_ACTION"
STOP_FRAME_LIMIT = "FRAME_LIMIT"
STOP_TOO_MANY_INVALID = "TOO_MANY_INVALID_FRAMES"
STOP_INPUT_EXHAUSTED = "INPUT_EXHAUSTED"


class SettingsError(ValueError):
    """The sequential settings are misconfigured."""


# ================================================================ settings
@dataclass
class SequentialSettings:
    """Sequential-collection settings. All values are provisional engineering choices."""

    max_frames: int
    min_valid_frames: int
    aggregation_window: int
    min_candidate_consistency: float
    max_consecutive_invalid_frames: int
    stop_on_actions: Tuple[str, ...]
    log_candidate: bool

    @classmethod
    def from_config(cls, overrides: Optional[Dict[str, Any]] = None) -> "SequentialSettings":
        values = dict(config.SEQUENTIAL)
        if overrides:
            values.update(overrides)
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise SettingsError(f"Unknown sequential setting(s): {sorted(unknown)}")
        values["stop_on_actions"] = tuple(values.get("stop_on_actions", ()))
        try:
            s = cls(**values)
        except TypeError as exc:
            raise SettingsError(f"Sequential settings are incomplete: {exc}") from exc
        s.validate()
        return s

    def validate(self) -> None:
        def pos_int(name: str, minimum: int) -> None:
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < minimum:
                raise SettingsError(f"{name} must be an integer >= {minimum}, got {v!r}.")

        pos_int("max_frames", 1)
        pos_int("min_valid_frames", 1)
        pos_int("aggregation_window", 1)
        pos_int("max_consecutive_invalid_frames", 0)
        if self.aggregation_window < self.min_valid_frames:
            raise SettingsError("aggregation_window must be at least min_valid_frames, or ACCEPT could never happen.")
        if self.min_valid_frames > self.max_frames:
            raise SettingsError("min_valid_frames cannot exceed max_frames.")
        c = self.min_candidate_consistency
        if isinstance(c, bool) or not isinstance(c, (int, float)) or not (0.5 < c <= 1.0):
            raise SettingsError("min_candidate_consistency must be greater than 0.5 and at most 1.0.")
        if not set(self.stop_on_actions) <= {ACCEPT, REJECT}:
            raise SettingsError("stop_on_actions may only contain ACCEPT and/or REJECT.")
        if not isinstance(self.log_candidate, bool):
            raise SettingsError("log_candidate must be True or False.")

    @property
    def frame_retry_limit(self) -> int:
        """Extra frames after the first. Given to the decision engine as its frame_retry_limit."""
        return self.max_frames - 1

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["stop_on_actions"] = list(self.stop_on_actions)
        return d


# ============================================================ data classes
@dataclass
class FrameInput:
    """Precomputed evidence for one frame (Step 6 open-set, Step 7 conformal, Step 4 quality).

    Attributes:
        error: Set by a capture/pipeline stage that failed (no face, unreadable image...).
            Such a frame is recorded as unusable.
        source_id: Optional frame identifier (e.g. a frame number). A repeated source_id is
            treated as the same frame and is not counted twice. Do not put personal data here.
        is_enhancement_retry: True when this is an enhanced re-processing of the PREVIOUS frame.
            It replaces that frame's evidence and does not use frame budget.
        evidence_from_enhanced_image / calibration_built_on_enhanced: see DecisionInput.
    """

    open_set: Optional[OpenSetResult] = None
    conformal: Optional[ConformalResult] = None
    quality: Optional[QualityResult] = None
    enhancement: Optional[Any] = None
    evidence_from_enhanced_image: bool = False
    calibration_built_on_enhanced: bool = False
    is_enhancement_retry: bool = False
    source_id: Optional[str] = None
    enhanced_calibration_available: Optional[bool] = None  # see DecisionInput
    error: Optional[str] = None


@dataclass
class FrameRecord:
    """Everything kept about one processed frame (raw results included, pixels excluded).

    Attributes:
        frame_index: Capture order of the frame (enhancement retries share their frame's index).
        attempt: 0 for the original, 1+ for enhancement retries of the same frame.
        usable: Whether the frame contributes evidence.
        invalid_reason: Why it is unusable.
        claim: The enrolled label if the open-set result was KNOWN_CANDIDATE, NO_MATCH if
            UNKNOWN_CANDIDATE, else None.
        frame_decision_*: What the Step 8 engine says about this frame ALONE (informational).
        raw: The FrameInput itself, with the original Step 4/6/7 result objects.
    """

    frame_index: int
    attempt: int
    usable: bool
    invalid_reason: Optional[str] = None
    candidate: Optional[str] = None
    claim: Optional[str] = None
    open_set_outcome: Optional[str] = None
    similarity: Optional[float] = None
    p_value: Optional[float] = None
    quality_category: Optional[str] = None
    source_id: Optional[str] = None
    frame_decision_action: Optional[str] = None
    frame_decision_status: Optional[str] = None
    frame_decision_code: Optional[str] = None
    raw: Optional[FrameInput] = None


@dataclass
class AggregatedEvidence:
    """The accumulated evidence handed to the decision engine.

    Attributes:
        decision_input: The DecisionInput built from the weakest frames, or None if there is no
            usable frame.
        consistent: Whether the window meets the consistency requirement.
        claim_type: "KNOWN", "UNKNOWN", "MIXED" or "NONE".
        modal_claim / consistency: Most common claim in the window and its share.
        window_frame_indices / support_frame_indices: Frames examined / frames that agree.
        representative: Which frame supplied each component of the decision input.
        similarity_stats / similarity_slope_per_frame: Descriptive only. They never drive decisions.
        notes: Cautions, including the correlated-frame caution.
    """

    decision_input: Optional[DecisionInput] = None
    consistent: bool = False
    claim_type: str = "NONE"
    modal_claim: Optional[str] = None
    consistency: float = 0.0
    window_frame_indices: List[int] = field(default_factory=list)
    support_frame_indices: List[int] = field(default_factory=list)
    representative: Dict[str, Optional[int]] = field(default_factory=dict)
    similarity_stats: Dict[str, float] = field(default_factory=dict)
    similarity_slope_per_frame: Optional[float] = None
    notes: List[str] = field(default_factory=lambda: [CORRELATION_CAUTION])


@dataclass
class StepOutcome:
    """Result of adding one frame."""

    record: Optional[FrameRecord]
    aggregated: Optional[AggregatedEvidence]
    decision: Optional[DecisionResult]
    finished: bool
    stop_reason: Optional[str]
    frames_processed: int
    error: Optional[str] = None  # set only when the frame was not processed (e.g. session already finished)

    @property
    def next_action(self) -> Optional[str]:
        return self.decision.action if self.decision is not None else None


# ============================================================ pure helpers
def candidate_consistency(claims: Sequence[Optional[str]]) -> Tuple[Optional[str], float, Dict[str, int]]:
    """Most common claim among frames, its share, and the counts.

    Args:
        claims: One entry per frame (a candidate label, NO_MATCH, or None for no claim).
            None entries are ignored.

    Returns:
        (modal claim or None, share in [0, 1] of the counted frames, counts per claim).
        Ties are broken by first occurrence, so the result is deterministic.
    """
    counts: Dict[str, int] = {}
    for c in claims:
        if c is not None:
            counts[c] = counts.get(c, 0) + 1
    if not counts:
        return None, 0.0, {}
    total = sum(counts.values())
    modal = max(counts, key=lambda k: (counts[k], -list(counts).index(k)))
    return modal, counts[modal] / total, counts


def similarity_slope(similarities: Sequence[float]) -> Optional[float]:
    """Least-squares slope of similarity against frame order (descriptive only). None if < 3 values."""
    vals = [float(s) for s in similarities if s is not None and np.isfinite(s)]
    if len(vals) < 3:
        return None
    return float(np.polyfit(np.arange(len(vals), dtype=float), np.asarray(vals), 1)[0])


def _claim_of(open_set: Optional[OpenSetResult]) -> Optional[str]:
    if open_set is None:
        return None
    if open_set.outcome == KNOWN_CANDIDATE:
        return open_set.best_candidate if isinstance(open_set.best_candidate, str) else None
    if open_set.outcome == UNKNOWN_CANDIDATE:
        return NO_MATCH
    return None


# ============================================================ aggregators
class WeakestLinkAggregator:
    """Baseline aggregation. See the module docstring for the rule and its limits."""

    name = "weakest_link_window"

    def aggregate(
        self, records: Sequence[FrameRecord], policy: DecisionPolicy, settings: SequentialSettings
    ) -> AggregatedEvidence:
        agg = AggregatedEvidence()
        # latest usable attempt per frame (enhancement retries REPLACE their frame, never add to it)
        latest: Dict[int, FrameRecord] = {}
        for rec in records:
            if rec.usable:
                latest[rec.frame_index] = rec
        frames = [latest[i] for i in sorted(latest)]
        window = frames[-settings.aggregation_window:]
        agg.window_frame_indices = [r.frame_index for r in window]
        if not window:
            agg.notes.append("No usable frame yet.")
            return agg

        modal, share, counts = candidate_consistency([r.claim for r in window])
        agg.modal_claim, agg.consistency = modal, share
        flags = {(r.raw.evidence_from_enhanced_image, r.raw.calibration_built_on_enhanced) for r in window}
        if len(flags) > 1:
            agg.notes.append("Frames in the window use different enhancement preprocessing; their p-values are not comparable.")
        agg.claim_type = "NONE" if modal is None else ("UNKNOWN" if modal == NO_MATCH else "KNOWN")
        if len(counts) > 1:
            agg.notes.append(f"Frames disagree on the claim (counts: {len(counts)} different claims).")
        agg.consistent = share >= settings.min_candidate_consistency and len(flags) == 1
        if not agg.consistent:
            agg.claim_type = "MIXED" if len(counts) > 1 or len(flags) > 1 else agg.claim_type

        support = [r for r in window if r.claim == modal] if agg.consistent else []
        agg.support_frame_indices = [r.frame_index for r in support]
        sims = [r.similarity for r in window if r.similarity is not None]
        if sims:
            agg.similarity_stats = {"min": float(min(sims)), "max": float(max(sims)), "mean": float(np.mean(sims))}
        agg.similarity_slope_per_frame = similarity_slope([r.similarity for r in frames])

        if not agg.consistent:
            return agg  # the manager routes inconsistent windows through the latest frame only

        known = agg.claim_type == "KNOWN"

        def slack(r: FrameRecord) -> float:
            o = r.raw.open_set
            s = o.best_score - policy.accept_min_similarity
            cands = o.candidates or []
            if len(cands) >= 2:
                s = min(s, (cands[0].score - cands[1].score) - policy.accept_min_margin)
            return float(s)

        # Open-set: least slack (match) or highest similarity (unknown): the frame closest to flipping the outcome.
        o_frame = min(support, key=slack) if known else max(support, key=lambda r: r.similarity)

        # Conformal: a missing/invalid p-value is the weakest link. Otherwise largest p (match) or smallest p (unknown).
        usable_p = [r for r in support if r.raw.conformal is not None and getattr(r.raw.conformal, "p_value", None) is not None
                    and getattr(r.raw.conformal, "error", None) is None and getattr(r.raw.conformal, "sufficient", False)
                    and r.p_value is not None]
        missing_p = [r for r in support if r not in usable_p]
        if missing_p:
            c_frame = missing_p[0]
        else:
            c_frame = max(usable_p, key=lambda r: r.p_value) if known else min(usable_p, key=lambda r: r.p_value)

        # Quality: worst category; frames without a category count as worst.
        def q_rank(r: FrameRecord) -> int:
            return _QUALITY_RANK.get(r.quality_category, 3)

        q_frame = max(support, key=q_rank)

        last = support[-1]
        agg.representative = {"open_set": o_frame.frame_index, "conformal": c_frame.frame_index, "quality": q_frame.frame_index}
        agg.decision_input = DecisionInput(
            open_set=o_frame.raw.open_set,
            conformal=c_frame.raw.conformal,
            quality=q_frame.raw.quality,
            enhancement=last.raw.enhancement,
            num_frames=len(support),
            evidence_from_enhanced_image=last.raw.evidence_from_enhanced_image,
            calibration_built_on_enhanced=last.raw.calibration_built_on_enhanced,
            enhanced_calibration_available=last.raw.enhanced_calibration_available,
        )
        return agg


# ================================================================== logging
class SequentialLogger:
    """Append-only local log of finished sessions (summaries only)."""

    def __init__(self, path: Optional[Path] = None, clock: Optional[Callable[[], datetime]] = None) -> None:
        self.path = Path(path or config.SEQUENTIAL_LOG_FILE)
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def log(self, summary: Dict[str, Any]) -> bool:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            rec = dict(summary, timestamp=self._clock().isoformat())
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, sort_keys=True, allow_nan=False) + "\n")
            return True
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("Sequential log write failed: %s", exc)
            return False

    def read_all(self) -> List[Dict[str, Any]]:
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


# ================================================================== manager
class SequentialEvidenceManager:
    """Processes frames one at a time and stops on a terminal decision or the frame budget.

    Usage:
        manager = SequentialEvidenceManager()
        for frame in frames:                       # FrameInput objects
            outcome = manager.add_frame(frame)
            if outcome.finished:
                break
        print(manager.summary())
    """

    def __init__(
        self,
        policy: Optional[DecisionPolicy] = None,
        settings: Optional[SequentialSettings] = None,
        aggregator: Optional[Any] = None,
        sequential_logger: Optional[SequentialLogger] = None,
        decision_logger: Optional[DecisionLogger] = None,
    ) -> None:
        self.settings = settings or SequentialSettings.from_config()
        self.settings.validate()
        self.base_policy = policy or DecisionPolicy.from_config()
        # Policy for the aggregated decision: the frame budget comes from the sequential settings,
        # and ACCEPT needs at least min_valid_frames agreeing frames.
        self.policy = replace(
            self.base_policy,
            min_frames_for_accept=max(self.base_policy.min_frames_for_accept, self.settings.min_valid_frames),
            frame_retry_limit=self.settings.frame_retry_limit,
        )
        self.policy.validate()
        self.aggregator = aggregator or WeakestLinkAggregator()
        if not callable(getattr(self.aggregator, "aggregate", None)):
            raise SettingsError("aggregator must provide an aggregate(records, policy, settings) method.")
        self.sequential_logger = sequential_logger
        self.decision_logger = decision_logger
        self.reset()

    # ---------------------------------------------------------- state
    def reset(self) -> None:
        self._records: List[FrameRecord] = []
        self._frames_processed = 0
        self._consecutive_invalid = 0
        self._seen_source_ids: set = set()
        self._finished = False
        self._stop_reason: Optional[str] = None
        self._last_decision: Optional[DecisionResult] = None
        self._last_aggregated: Optional[AggregatedEvidence] = None
        self._logged = False

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def frames_processed(self) -> int:
        return self._frames_processed

    @property
    def stop_reason(self) -> Optional[str]:
        return self._stop_reason

    @property
    def last_decision(self) -> Optional[DecisionResult]:
        return self._last_decision

    @property
    def history(self) -> List[FrameRecord]:
        """All per-frame records in order (a new list; the records hold the raw results)."""
        return list(self._records)

    # ---------------------------------------------------------- main step
    def add_frame(self, frame: Any) -> StepOutcome:
        """Process one frame and return the updated decision. Never raises for bad frames."""
        if self._finished:
            return StepOutcome(None, self._last_aggregated, self._last_decision, True, self._stop_reason,
                               self._frames_processed, error="Session already finished; frame not processed.")

        retry_of_previous = isinstance(frame, FrameInput) and frame.is_enhancement_retry
        rec = self._make_record(frame, retry_of_previous)
        if not retry_of_previous:
            self._frames_processed += 1
            self._consecutive_invalid = 0 if rec.usable else self._consecutive_invalid + 1
        self._records.append(rec)

        too_many_invalid = (not rec.usable and not retry_of_previous
                            and self._consecutive_invalid > self.settings.max_consecutive_invalid_frames)

        agg = self.aggregator.aggregate(self._records, self.policy, self.settings)
        decision = self._decide(agg, force_exhausted=too_many_invalid)
        self._last_aggregated, self._last_decision = agg, decision

        # A genuine ACCEPT/REJECT is TERMINAL_ACTION. A fail-closed REJECT (or flagged CAPTURE) that only
        # happened because no retries were left is reported as FRAME_LIMIT.
        stop = None
        if too_many_invalid:
            stop = STOP_TOO_MANY_INVALID
        elif decision.action in self.settings.stop_on_actions and not decision.retry_budget_exhausted:
            stop = STOP_TERMINAL
        elif decision.action in (ACCEPT, REJECT) and decision.retry_budget_exhausted:
            stop = STOP_FRAME_LIMIT
        elif self._frames_processed >= self.settings.max_frames and decision.action != ENHANCE_AND_RETRY:
            stop = STOP_FRAME_LIMIT
        if stop:
            self._finished, self._stop_reason = True, stop
            self._write_log()
        return StepOutcome(rec, agg, decision, self._finished, self._stop_reason, self._frames_processed)

    def run(
        self,
        frames: Iterable[Any],
        enhancement_retry: Optional[Callable[[FrameRecord], Any]] = None,
    ) -> StepOutcome:
        """Feed frames one by one until the session finishes. Unused frames are not consumed.

        Args:
            frames: Iterable (a generator is ideal) of FrameInput objects.
            enhancement_retry: Optional callback. When the engine answers ENHANCE_AND_RETRY it is
                called with the latest record and must return an enhanced-retry FrameInput
                (is_enhancement_retry=True). Without it, the recommendation is recorded and the
                next frame is used instead.
        """
        outcome: Optional[StepOutcome] = None
        for frame in frames:
            outcome = self.add_frame(frame)
            while (not outcome.finished and outcome.next_action == ENHANCE_AND_RETRY
                   and enhancement_retry is not None):
                retry_frame = enhancement_retry(self._records[-1])
                outcome = self.add_frame(retry_frame)
            if outcome.finished:
                return outcome
        if outcome is None:
            outcome = StepOutcome(None, None, None, False, None, 0)
        if not self._finished:
            self._finished, self._stop_reason = True, STOP_INPUT_EXHAUSTED
            self._write_log()
            outcome = replace(outcome, finished=True, stop_reason=STOP_INPUT_EXHAUSTED)
        return outcome

    # ---------------------------------------------------------- internals
    def _make_record(self, frame: Any, retry_of_previous: bool) -> FrameRecord:
        if retry_of_previous:
            prev = self._records[-1] if self._records else None
            index = prev.frame_index if prev else self._frames_processed
            attempt = sum(1 for r in self._records if r.frame_index == index)
        else:
            index, attempt = self._frames_processed, 0
        rec = FrameRecord(frame_index=index, attempt=attempt, usable=False)

        if not isinstance(frame, FrameInput):
            rec.invalid_reason = f"frame is not a FrameInput ({type(frame).__name__})"
            return rec
        rec.raw, rec.source_id = frame, frame.source_id
        if retry_of_previous and not self._records:
            rec.invalid_reason = "enhancement retry received before any frame"
            return rec
        if frame.error:
            rec.invalid_reason = f"capture failed: {frame.error}"
            return rec
        if frame.source_id is not None:
            if frame.source_id in self._seen_source_ids and not retry_of_previous:
                rec.invalid_reason = "duplicate source_id: the same frame is not counted twice"
                return rec
            self._seen_source_ids.add(frame.source_id)

        o = frame.open_set
        rec.open_set_outcome = getattr(o, "outcome", None)
        rec.quality_category = getattr(frame.quality, "category", None) if frame.quality is not None else None
        conf = frame.conformal
        p = getattr(conf, "p_value", None) if conf is not None and getattr(conf, "error", None) is None else None
        rec.p_value = float(p) if isinstance(p, (int, float)) and not isinstance(p, bool) and np.isfinite(p) else None

        # Judge the frame alone with the Step 8 engine (neutral retry state, original policy).
        single = decide(DecisionInput(open_set=o, conformal=conf, quality=frame.quality,
                                      evidence_from_enhanced_image=frame.evidence_from_enhanced_image,
                                      calibration_built_on_enhanced=frame.calibration_built_on_enhanced,
                                      enhanced_calibration_available=frame.enhanced_calibration_available),
                        self.base_policy)
        rec.frame_decision_action = single.action
        rec.frame_decision_status = single.evidence_status
        rec.frame_decision_code = single.reason_code
        unusable = (
            o is None
            or rec.open_set_outcome not in (KNOWN_CANDIDATE, UNKNOWN_CANDIDATE)
            or single.evidence_status == INVALID_INPUT
            or single.reason_code == "CAPTURE_CONTRADICTORY_INPUT"
            or single.candidate is None
            or single.similarity is None
        )
        if unusable:
            rec.invalid_reason = ("no usable open-set result" if o is None or rec.open_set_outcome == INSUFFICIENT_DATA
                                  else f"open-set evidence rejected by the engine ({single.reason_code})")
            return rec
        rec.usable = True
        rec.candidate, rec.similarity = single.candidate, single.similarity
        rec.claim = _claim_of(o)
        return rec

    def _retry_state(self, force_exhausted: bool) -> RetryState:
        frame_retries = self.settings.frame_retry_limit if force_exhausted else max(0, self._frames_processed - 1)
        last_index = self._records[-1].frame_index if self._records else 0
        enh_used = sum(1 for r in self._records if r.frame_index == last_index) - 1 if self._records else 0
        return RetryState(max(0, enh_used), frame_retries)

    def _decide(self, agg: AggregatedEvidence, force_exhausted: bool) -> DecisionResult:
        retry = self._retry_state(force_exhausted)
        if agg.decision_input is not None:
            inp = replace(agg.decision_input, retry=retry)
        else:
            # No usable frame, or an inconsistent window: route through the latest usable frame only.
            latest = next((r for r in reversed(self._records) if r.usable), None)
            if latest is not None and not agg.consistent and agg.claim_type in ("MIXED",):
                f = latest.raw
                inp = DecisionInput(open_set=f.open_set, conformal=f.conformal, quality=f.quality, enhancement=f.enhancement,
                                    num_frames=self.policy.min_frames_for_accept, evidence_from_enhanced_image=f.evidence_from_enhanced_image,
                                    calibration_built_on_enhanced=f.calibration_built_on_enhanced,
                                    enhanced_calibration_available=f.enhanced_calibration_available, retry=retry)
            else:
                inp = DecisionInput(retry=retry)
        result = decide(inp, self.policy, self.decision_logger)

        frames_left = 0 if force_exhausted else max(0, self.settings.max_frames - self._frames_processed)
        if agg.claim_type == "MIXED" and not result.retry_budget_exhausted:
            disagree = ("Recent frames disagree (different candidates, match versus no match, or different "
                        "preprocessing), so no final decision is made from them.")
            if result.action == ACCEPT or (result.action == REJECT and result.rejected_for_unknown_person_evidence):
                return self._downgrade(result, "CAPTURE_FRAMES_DISAGREE", CONFLICTING_EVIDENCE, disagree, frames_left)
            if result.action == CAPTURE_ANOTHER_FRAME:
                return replace(result, evidence_status=CONFLICTING_EVIDENCE, reason_code="CAPTURE_FRAMES_DISAGREE",
                               reason=disagree + " " + result.reason)
        if result.action == REJECT and result.rejected_for_unknown_person_evidence and len(agg.support_frame_indices) < self.settings.min_valid_frames:
            return self._downgrade(result, "CAPTURE_MORE_VALID_FRAMES_NEEDED", INSUFFICIENT_EVIDENCE,
                                   f"Unknown-person evidence from {len(agg.support_frame_indices)} usable frame(s); "
                                   f"{self.settings.min_valid_frames} are required before rejecting.", frames_left)
        return result

    def _downgrade(self, res: DecisionResult, code: str, status: str, reason: str, frames_left: int) -> DecisionResult:
        trace = list(res.trace) + [f"sequential safeguard: {code}"]
        if frames_left > 0:
            return replace(
                res, action=CAPTURE_ANOTHER_FRAME, evidence_status=status, reason_code=code,
                reason=reason + " Another frame is needed.",
                recommended_next_action="Capture a new frame and call add_frame() again.",
                rejected_for_unknown_person_evidence=False, trace=trace,
            )
        if self.policy.on_retry_exhausted == REJECT:
            return replace(
                res, action=REJECT, evidence_status=INSUFFICIENT_EVIDENCE, reason_code="REJECT_RETRY_LIMIT_FAIL_CLOSED",
                reason=reason + " No frames are left, so the policy fails closed. This is NOT an unknown-person finding.",
                recommended_next_action="Do not grant an identity. Escalate for another attempt or manual review.",
                rejected_for_unknown_person_evidence=False, retry_budget_exhausted=True, trace=trace,
            )
        return replace(
            res, action=CAPTURE_ANOTHER_FRAME, evidence_status=INSUFFICIENT_EVIDENCE,
            reason_code="CAPTURE_RETRY_LIMIT_REACHED", reason=reason + " No frames are left.",
            recommended_next_action="Stop automatic retries and escalate (manual review).",
            rejected_for_unknown_person_evidence=False, retry_budget_exhausted=True, trace=trace,
        )

    # ---------------------------------------------------------- summary/log
    def summary(self) -> Dict[str, Any]:
        """JSON-safe session summary. Per-frame entries hold no images, embeddings or paths."""
        agg, dec = self._last_aggregated, self._last_decision
        usable = [r for r in self._records if r.usable]
        frames = []
        for r in self._records:
            entry = {
                "frame_index": r.frame_index, "attempt": r.attempt, "usable": r.usable,
                "invalid_reason": r.invalid_reason,
                "claim_type": None if r.claim is None else ("UNKNOWN" if r.claim == NO_MATCH else "KNOWN"),
                "similarity": r.similarity, "p_value": r.p_value, "quality_category": r.quality_category,
                "frame_decision_action": r.frame_decision_action,
            }
            if self.settings.log_candidate:
                entry["candidate"] = r.candidate
            frames.append(entry)
        return {
            "aggregator": getattr(self.aggregator, "name", type(self.aggregator).__name__),
            "settings": self.settings.to_dict(),
            "policy_version": self.policy.policy_version,
            "frames_processed": self._frames_processed,
            "records": len(self._records),
            "usable_records": len(usable),
            "invalid_records": len(self._records) - len(usable),
            "finished": self._finished,
            "stop_reason": self._stop_reason,
            "final_action": dec.action if dec else None,
            "final_evidence_status": dec.evidence_status if dec else None,
            "final_reason_code": dec.reason_code if dec else None,
            "final_reason": dec.reason if dec else None,
            "retry_budget_exhausted": dec.retry_budget_exhausted if dec else None,
            "rejected_for_unknown_person_evidence": dec.rejected_for_unknown_person_evidence if dec else None,
            "candidate_consistency": agg.consistency if agg else None,
            "claim_type": agg.claim_type if agg else None,
            "window_frame_indices": agg.window_frame_indices if agg else [],
            "similarity_slope_per_frame": agg.similarity_slope_per_frame if agg else None,
            "frames": frames,
            "correlation_caution": CORRELATION_CAUTION,
            "provisional": True,
        }

    def _write_log(self) -> None:
        if self.sequential_logger is not None and not self._logged:
            self._logged = self.sequential_logger.log(self.summary())


# ============================================================= pipeline glue
def frame_from_image(
    image: ImageInput,
    calibration: CalibrationSet,
    enrollment: EnrollmentDB,
    model=None,
    detector=None,
    mode: str = POOLED,
    source_id: Optional[str] = None,
) -> FrameInput:
    """Run Steps 2-7 on one image (original crop, no enhancement) and return a FrameInput.

    Exactly one face is required. A frame with no face, several faces or any pipeline error
    becomes an unusable FrameInput (`error` set) so the session can carry on.
    """
    emb = extract_embeddings(image, model=model, detector=detector)
    if not emb.ok:
        return FrameInput(error=emb.error, source_id=source_id)
    if len(emb.faces) != 1:
        return FrameInput(error=f"{len(emb.faces)} faces found; exactly one is required", source_id=source_id)
    try:
        crop = crop_face_region(load_image(image), emb.faces[0])
    except (FileNotFoundError, ValueError) as exc:
        return FrameInput(error=str(exc), source_id=source_id)
    quality = assess_image_quality(crop, color_order="RGB") if crop is not None else None
    category = quality.category if quality is not None and quality.ok else None
    vec = emb.embeddings[0]
    return FrameInput(
        open_set=recognize_embedding(vec, enrollment=enrollment, quality_category=category),
        conformal=calibration.evaluate_embedding(vec, enrollment, mode, category),
        quality=quality,
        source_id=source_id,
    )


def frames_from_images(
    images: Iterable[ImageInput],
    calibration: CalibrationSet,
    enrollment: EnrollmentDB,
    model=None,
    detector=None,
    mode: str = POOLED,
):
    """Lazily turn images into FrameInputs, one at a time (so early stopping skips later images)."""
    for n, img in enumerate(images):
        yield frame_from_image(img, calibration, enrollment, model, detector, mode, source_id=f"image_{n}")


# --------------------------------------------------------------------- CLI
def _print_outcome(n: int, out: StepOutcome) -> None:
    rec, dec = out.record, out.decision
    if rec is None:
        print(f"Frame {n}: {out.error}")
        return
    state = "usable" if rec.usable else f"UNUSABLE ({rec.invalid_reason})"
    print(f"Frame {n}: {state}; similarity={rec.similarity}, p={rec.p_value}, quality={rec.quality_category}")
    if dec is not None:
        print(f"   -> {dec.action} ({dec.evidence_status}): {dec.reason}")


if __name__ == "__main__":
    import argparse

    from modules.conformal_calibration import CalibrationError, load_calibration

    parser = argparse.ArgumentParser(description="Sequential evidence collection (local, CPU).")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("settings", help="Show sequential settings and which are provisional")
    p_run = sub.add_parser("run", help="Process image files as consecutive frames, in order")
    p_run.add_argument("images", nargs="+")
    p_run.add_argument("--mode", choices=[POOLED, QUALITY], default=POOLED)
    p_run.add_argument("--no-log", action="store_true", help="Do not write to data\\sequential_evidence_log.jsonl")
    sub.add_parser("log", help="Show the stored session summaries")
    args = parser.parse_args()

    try:
        if args.command == "settings":
            s = SequentialSettings.from_config()
            print("Sequential settings (ALL provisional engineering choices, not validated):")
            for k, v in s.to_dict().items():
                print(f"  {k}: {v}   [{config.SEQUENTIAL_STATUS.get(k, '')}]")
            print(f"  frame_retry_limit given to the decision engine: {s.frame_retry_limit}")
        elif args.command == "log":
            rows = SequentialLogger().read_all()
            print(f"{len(rows)} logged session(s)")
            for r in rows:
                print(f"  {r['timestamp']}  frames={r['frames_processed']}  stop={r['stop_reason']}  action={r['final_action']}")
        else:
            manager = SequentialEvidenceManager(
                sequential_logger=None if args.no_log else SequentialLogger(), decision_logger=None if args.no_log else DecisionLogger()
            )
            stream = frames_from_images(args.images, load_calibration(), load_enrollment(), mode=args.mode)
            counter = 0
            for frame in stream:
                counter += 1
                out = manager.add_frame(frame)
                _print_outcome(counter, out)
                if out.finished:
                    break
            if not manager.finished:
                manager.run([])
            s = manager.summary()
            print(f"Finished: stop reason {s['stop_reason']}, final action {s['final_action']}, "
                  f"frames processed {s['frames_processed']} of {len(args.images)} supplied.")
            print(CORRELATION_CAUTION)
    except (CalibrationError, EnrollmentError, SettingsError) as exc:
        print(f"Error: {exc}")
