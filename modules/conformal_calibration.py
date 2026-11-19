"""Conformal calibration for open-set face recognition.

Purpose
    Turn "how similar is this face to the gallery?" into a conformal p-value,
    measured against faces of people who are NOT enrolled. This module only
    CALIBRATES and SCORES. It never accepts or rejects anyone, and it does not
    change recognition. Decisions belong to a later step.

Setup (the null hypothesis H0 = "the query is an unknown person")
    - Calibration set: faces of identities that are NOT in the enrollment
      gallery and not in the final test set.
    - For each sample: max_similarity = highest cosine similarity to any enrolled
      identity (Step 6 / Step 3 scoring on L2-normalised FaceNet embeddings).
    - Nonconformity score s = max_similarity.
      A HIGH score means "unusually similar to the gallery for an unknown
      person", which is the atypical direction under H0.

    NOTE on the orientation of the score: the brief suggested s = 1 - max_similarity
    together with p = (1 + #{calibration s_i >= s}) / (n + 1). With a calibration
    set of UNKNOWN people that pairing is backwards: a face that matches the gallery
    very well has a small s, so many calibration scores are >= s and p comes out
    LARGE (near 1), and a face less similar than typical strangers gets a SMALL p.
    This module therefore uses s = max_similarity, which keeps the requested
    p-value formula and ">=" comparison exactly, and makes a SMALL p mean
    "more similar to the gallery than most unknown people". (The two choices are
    mirror images: using 1 - max_similarity with "<=" gives the same p-values.)

Conformal p-value (finite-sample)
        p = (1 + #{ i : s_i >= s_query }) / (n + 1)
    with n valid calibration scores. Ties count as "greater than or equal", which
    is the conservative direction. The smallest possible p is 1 / (n + 1), so a
    target level alpha needs n >= 1/alpha - 1 samples before p can reach it.
    Worked example: calibration scores [0.1, 0.2, 0.3, 0.4, 0.5], query 0.35.
    Scores >= 0.35 are 0.4 and 0.5, so p = (1 + 2) / (5 + 1) = 0.5.

Statistical assumptions and limits (read before using the numbers)
    1. Exchangeability. The guarantee holds only if the query's score and the
       calibration scores are exchangeable under H0, i.e. an unknown query is
       "just another draw" from the same process as the calibration samples.
    2. Comparable distributions. Calibration and query data must come from
       comparable conditions: same camera type, lighting, pose range, detector,
       preprocessing (including Step 5 enhancement: if queries are enhanced,
       calibration images must be enhanced the same way), and the SAME gallery.
    3. Things that break it: camera changes, quality shifts, dataset shifts,
       and identity overlap between calibration, enrollment and test sets.
    4. A p-value is NOT the probability that a person is genuine (or unknown).
    5. A small p only says the query looks unusual compared with the unknown-person
       calibration scores. It does not prove identity.
    6. The guarantee is marginal: it holds on average over calibration draws and
       queries. It is not conditional on a given person, a given image quality, or
       a given gallery size, and it is not automatically a biometric
       false-acceptance-rate guarantee. For an unknown query under H0,
       P(p <= alpha) <= alpha, nothing more.
    7. Many frames from one video, or many photos of one person, are strongly
       correlated. They must not be treated as independent calibration samples.
       Each sample records its (pseudonymous) identity so this can be inspected.
    8. Quality-specific calibration only helps if the quality categories and their
       thresholds are fixed BEFORE final testing. Re-defining them after looking
       at test results invalidates the procedure.
    9. Simulation tests check the implementation only. They say nothing about
       real-world performance.

Storage: data/calibration/calibration_scores.json (plain JSON, no pickle). It
holds scores, pseudonymous identity IDs, quality categories and the configuration
needed to reproduce the calibration. It holds NO images, NO embeddings, NO file
paths and NO timestamps. Everything stays on this machine.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import config
from modules.face_detection import Face, ImageInput, load_image
from modules.face_recognition import (
    EnrollmentDB,
    EnrollmentError,
    compare_to_enrolled,
    extract_embeddings,
    load_enrollment,
)
from modules.image_quality import GOOD, MODERATE, POOR, assess_image_quality, crop_face_region
from modules.open_set_recognition import clean_enrollment, validate_embedding

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
QUALITY_CATEGORIES = (GOOD, MODERATE, POOR)
POOLED, QUALITY = "pooled", "quality"
SCORE_DEFINITION = (
    "nonconformity_score = max cosine similarity to any enrolled identity "
    "(higher = more unlike an unknown person)"
)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
INTERPRETATION_NOTE = (
    "A conformal p-value is not the probability that a person is genuine. A small value means the "
    "query is unusual compared with the unknown-person calibration scores. The guarantee is marginal "
    "and needs exchangeable, comparable data."
)


class CalibrationError(ValueError):
    """Calibration data or a calibration file is invalid."""


# ------------------------------------------------------------- data classes
@dataclass(frozen=True)
class CalibrationSample:
    """One calibration measurement (no image, no embedding, no path).

    Attributes:
        sample_id: Unique ID of this sample.
        identity: Pseudonymous ID of the calibration person (NOT enrolled).
        max_similarity: Highest cosine similarity to any enrolled identity.
        nonconformity_score: The score used for p-values (= max_similarity).
        quality_category: Step 4 category (GOOD/MODERATE/POOR) or None.
    """

    sample_id: str
    identity: str
    max_similarity: float
    nonconformity_score: float
    quality_category: Optional[str] = None


@dataclass
class CalibrationInput:
    """A validated-on-use input for the builder: one embedding plus metadata."""

    sample_id: str
    identity: str
    embedding: np.ndarray
    quality_category: Optional[str] = None


@dataclass
class ConformalResult:
    """A conformal p-value and the calibration data behind it. Never an accept/reject.

    Attributes:
        p_value: The p-value, or None if it could not be computed (see `error`).
        n_calibration: Number of calibration samples used.
        mode: "pooled" or "quality".
        quality_category: Category used in "quality" mode, else None.
        query_score / query_max_similarity: The query's score and max similarity.
        min_possible_p: 1 / (n + 1), the smallest p this calibration set can give.
        required_samples: Samples needed before a p-value is reported.
        sufficient: Whether the calibration set was large enough.
        error: Why no p-value was produced (None on success).
    """

    p_value: Optional[float] = None
    n_calibration: int = 0
    mode: str = POOLED
    quality_category: Optional[str] = None
    query_score: Optional[float] = None
    query_max_similarity: Optional[float] = None
    min_possible_p: Optional[float] = None
    required_samples: int = 0
    sufficient: bool = False
    error: Optional[str] = None
    note: str = INTERPRETATION_NOTE

    @property
    def ok(self) -> bool:
        return self.error is None and self.p_value is not None


@dataclass
class BuildReport:
    """Result of building a calibration set: the set plus what was skipped and why."""

    calibration_set: "CalibrationSet"
    skipped: List[Tuple[str, str]] = field(default_factory=list)  # (sample_id, reason)
    warnings: List[str] = field(default_factory=list)


# ------------------------------------------------------------- pure math
def nonconformity_from_similarity(max_similarity: float) -> float:
    """Nonconformity score for a max cosine similarity (same rule for calibration and queries).

    Raises:
        CalibrationError: If the value is not a finite number within [-1, 1]
            (a tiny float tolerance is allowed and clipped).
    """
    try:
        value = float(max_similarity)
    except (TypeError, ValueError) as exc:
        raise CalibrationError(f"Similarity is not a number: {max_similarity!r}") from exc
    if not math.isfinite(value):
        raise CalibrationError("Similarity is NaN or infinite.")
    if value < -1.0 - 1e-4 or value > 1.0 + 1e-4:
        raise CalibrationError(f"Cosine similarity must be within [-1, 1], got {value}.")
    return float(min(1.0, max(-1.0, value)))


def required_samples(alpha: Optional[float] = None, override: Optional[int] = None) -> int:
    """Smallest calibration size that lets a p-value reach alpha: ceil(1/alpha) - 1.

    `override` (or config.CONFORMAL["min_calibration_samples"]) replaces it.
    """
    if override is None:
        override = config.CONFORMAL.get("min_calibration_samples")
    if override is not None:
        if int(override) < 1:
            raise CalibrationError("min_calibration_samples must be at least 1.")
        return int(override)
    alpha = config.CONFORMAL["alpha"] if alpha is None else alpha
    if not (0 < alpha < 1):
        raise CalibrationError("alpha must be between 0 and 1 (exclusive).")
    return max(1, math.ceil(round(1.0 / alpha, 9)) - 1)


def conformal_p_value(
    query_score: float, calibration_scores: Sequence[float], min_samples: int = 1
) -> Tuple[float, int]:
    """Finite-sample conformal p-value: (1 + #{s_i >= s_query}) / (n + 1).

    Ties count as greater-than-or-equal.

    Returns:
        (p_value, n) where n is the number of calibration scores used.

    Raises:
        CalibrationError: Empty or too-small calibration data, or any score that is
            not a finite number.
    """
    try:
        q = float(query_score)
    except (TypeError, ValueError) as exc:
        raise CalibrationError(f"Query score is not a number: {query_score!r}") from exc
    if not math.isfinite(q):
        raise CalibrationError("Query score is NaN or infinite.")
    try:
        cal = np.asarray(calibration_scores, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise CalibrationError(f"Calibration scores are not numeric: {exc}") from exc
    if cal.ndim != 1:
        raise CalibrationError(f"Calibration scores must be 1-D, got shape {cal.shape}.")
    if cal.size == 0:
        raise CalibrationError("Calibration data is empty.")
    if not np.all(np.isfinite(cal)):
        raise CalibrationError("Calibration scores contain NaN or infinite values.")
    n = int(cal.size)
    if n < max(1, int(min_samples)):
        raise CalibrationError(f"Only {n} calibration sample(s); at least {int(min_samples)} required.")
    return (1.0 + float(np.sum(cal >= q))) / (n + 1.0), n


# ------------------------------------------------------ gallery scoring
def enrollment_fingerprint(db: EnrollmentDB) -> str:
    """SHA-256 fingerprint of the usable enrollment records (labels + embeddings + model).

    Calibration is only valid for the gallery it was computed against. The
    fingerprint lets us detect when the gallery has changed since calibration.

    Raises:
        CalibrationError: If the enrollment data is unusable.
    """
    clean, _, notes = clean_enrollment(db)
    if clean is None:
        raise CalibrationError(f"Enrollment data unusable: {' '.join(notes)}")
    h = hashlib.sha256()
    h.update(str(clean.model).encode("utf-8"))
    for label in clean.labels:
        h.update(b"\x1f" + label.encode("utf-8"))
    h.update(np.ascontiguousarray(clean.embeddings, dtype="<f4").tobytes())
    return h.hexdigest()


def max_similarity_to_gallery(embedding, db: EnrollmentDB) -> float:
    """Highest cosine similarity between a query embedding and any enrolled identity.

    Uses Step 6 validation/cleaning and Step 3 scoring, so calibration and
    queries are scored by exactly the same code.

    Raises:
        CalibrationError: Invalid embedding or unusable enrollment data.
    """
    try:
        query = validate_embedding(embedding)
    except ValueError as exc:
        raise CalibrationError(f"Invalid embedding: {exc}") from exc
    clean, _, notes = clean_enrollment(db)
    if clean is None:
        raise CalibrationError(f"Enrollment data unusable: {' '.join(notes)}")
    comparison = compare_to_enrolled(query, clean, threshold=None)
    if not comparison.ok:
        raise CalibrationError(f"Comparison failed: {comparison.error}")
    return nonconformity_from_similarity(comparison.best_score)


# ---------------------------------------------------------- calibration set
@dataclass
class CalibrationSet:
    """Calibration scores plus the metadata needed to reproduce them."""

    samples: List[CalibrationSample] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)

    # --- views
    def scores(self, quality_category: Optional[str] = None) -> np.ndarray:
        """Scores for all samples (None) or only for one quality category."""
        if quality_category is None:
            picked = self.samples
        else:
            picked = [s for s in self.samples if s.quality_category == quality_category]
        return np.array([s.nonconformity_score for s in picked], dtype=np.float64)

    def counts_by_category(self) -> Dict[str, int]:
        counts = {c: 0 for c in QUALITY_CATEGORIES}
        counts["UNKNOWN"] = 0
        for s in self.samples:
            counts[s.quality_category if s.quality_category in QUALITY_CATEGORIES else "UNKNOWN"] += 1
        return counts

    @property
    def identities(self) -> List[str]:
        return sorted({s.identity for s in self.samples})

    @property
    def identity_counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for s in self.samples:
            out[s.identity] = out.get(s.identity, 0) + 1
        return out

    def __len__(self) -> int:
        return len(self.samples)

    # --- p-values
    def evaluate_score(
        self,
        query_score: float,
        mode: str = POOLED,
        quality_category: Optional[str] = None,
        min_samples: Optional[int] = None,
        query_max_similarity: Optional[float] = None,
    ) -> ConformalResult:
        """Conformal p-value for a query score. Never raises, never accepts/rejects.

        Args:
            query_score: Query nonconformity score (see nonconformity_from_similarity).
            mode: "pooled" uses every calibration sample. "quality" uses only samples
                of `quality_category`.
            quality_category: Required in "quality" mode.
            min_samples: Override of the minimum calibration size.

        In "quality" mode there is NO fallback: if that category has too few
        samples, the result has p_value None and an error explaining it.
        """
        result = ConformalResult(
            mode=mode, quality_category=quality_category, query_max_similarity=query_max_similarity
        )
        try:
            need = required_samples(override=min_samples)
            result.required_samples = need
            if mode == POOLED:
                result.quality_category = None
                cal = self.scores()
            elif mode == QUALITY:
                if quality_category not in QUALITY_CATEGORIES:
                    raise CalibrationError(
                        f"Quality mode needs a category in {QUALITY_CATEGORIES}, got {quality_category!r}. "
                        "No fallback to another category is made."
                    )
                cal = self.scores(quality_category)
            else:
                raise CalibrationError(f"mode must be '{POOLED}' or '{QUALITY}', got {mode!r}.")

            result.n_calibration = int(cal.size)
            result.min_possible_p = 1.0 / (cal.size + 1.0)
            result.query_score = float(query_score) if np.isfinite(query_score) else None
            if cal.size < need:
                label = f"quality category {quality_category}" if mode == QUALITY else "pooled set"
                raise CalibrationError(
                    f"Insufficient calibration data for the {label}: {cal.size} sample(s), {need} required. "
                    "No p-value is reported and no other category is used instead."
                )
            result.sufficient = True
            result.p_value, result.n_calibration = conformal_p_value(query_score, cal, need)
        except CalibrationError as exc:
            result.p_value, result.error = None, str(exc)
        return result

    def evaluate_both(
        self, query_score: float, quality_category: Optional[str], min_samples: Optional[int] = None
    ) -> Dict[str, ConformalResult]:
        """Pooled and quality-specific p-values side by side, for comparison."""
        return {
            POOLED: self.evaluate_score(query_score, POOLED, None, min_samples),
            QUALITY: self.evaluate_score(query_score, QUALITY, quality_category, min_samples),
        }

    def evaluate_embedding(
        self,
        embedding,
        enrollment: EnrollmentDB,
        mode: str = POOLED,
        quality_category: Optional[str] = None,
        min_samples: Optional[int] = None,
    ) -> ConformalResult:
        """Score a query embedding against the gallery and return its p-value.

        Refuses (error result) if the gallery differs from the one used for calibration.
        """
        try:
            self.check_gallery(enrollment)
            sim = max_similarity_to_gallery(embedding, enrollment)
        except CalibrationError as exc:
            return ConformalResult(mode=mode, quality_category=quality_category, error=str(exc))
        return self.evaluate_score(
            nonconformity_from_similarity(sim), mode, quality_category, min_samples, query_max_similarity=sim
        )

    # --- validity checks
    def check_gallery(self, enrollment: EnrollmentDB) -> None:
        """Raise CalibrationError if the gallery or model differs from calibration time."""
        expected = self.metadata.get("enrollment_fingerprint")
        if not expected:
            raise CalibrationError("Calibration file has no enrollment fingerprint.")
        if enrollment_fingerprint(enrollment) != expected:
            raise CalibrationError(
                "The enrollment gallery has changed since calibration. Re-run calibration for this gallery."
            )

    def check_disjoint(self, other_identities: Iterable[str], other_name: str = "test") -> List[str]:
        """Return identity IDs that appear in BOTH this calibration set and another set.

        Use it with final test identities. An empty list means no overlap by label.
        Label checks cannot detect the same person stored under two different IDs.
        """
        mine = {_norm(i) for i in self.identities}
        return sorted({i for i in other_identities if _norm(i) in mine})


def _norm(label: str) -> str:
    return str(label).strip().casefold()


# ---------------------------------------------------------------- building
def build_calibration_set(
    inputs: Sequence[CalibrationInput],
    enrollment: EnrollmentDB,
    extra_metadata: Optional[Dict] = None,
) -> BuildReport:
    """Score calibration embeddings against the gallery and collect them into a set.

    A sample is skipped (and reported) if its identity is enrolled, its ID is
    duplicated, its quality category is invalid, or its embedding is invalid.
    No sample is invented or repaired.

    Raises:
        CalibrationError: If the enrollment data is unusable (nothing can be scored).
    """
    clean, _, notes = clean_enrollment(enrollment)
    if clean is None:
        raise CalibrationError(f"Enrollment data unusable: {' '.join(notes)}")
    fingerprint = enrollment_fingerprint(enrollment)
    enrolled = {_norm(lab) for lab in clean.labels}

    samples: List[CalibrationSample] = []
    skipped: List[Tuple[str, str]] = []
    seen: set = set()
    for item in inputs:
        sid = str(item.sample_id)
        identity = str(item.identity).strip()
        if sid in seen:
            skipped.append((sid, "duplicate sample_id"))
            continue
        seen.add(sid)
        if not identity:
            skipped.append((sid, "blank calibration identity"))
            continue
        if _norm(identity) in enrolled:
            skipped.append((sid, f"identity '{identity}' is enrolled in the gallery; calibration needs non-enrolled people"))
            continue
        if item.quality_category is not None and item.quality_category not in QUALITY_CATEGORIES:
            skipped.append((sid, f"invalid quality category {item.quality_category!r}"))
            continue
        try:
            sim = max_similarity_to_gallery(item.embedding, clean)
        except CalibrationError as exc:
            skipped.append((sid, str(exc)))
            continue
        samples.append(
            CalibrationSample(
                sample_id=sid,
                identity=identity,
                max_similarity=sim,
                nonconformity_score=nonconformity_from_similarity(sim),
                quality_category=item.quality_category,
            )
        )

    metadata = {
        "enrollment_fingerprint": fingerprint,
        "embedding_model": clean.model or config.RECOGNITION["pretrained"],
        "num_enrolled_identities": len(set(clean.labels)),
        "num_enrolled_samples": len(clean.labels),
        "preprocessing": "original face crops, no enhancement",
        "quality_thresholds": {k: v for k, v in config.QUALITY.items()},
        "alpha_for_required_samples": config.CONFORMAL["alpha"],
        "detection": dict(config.DETECTION, thresholds=list(config.DETECTION["thresholds"])),
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    cal = CalibrationSet(samples=samples, metadata=metadata)
    warnings: List[str] = []
    if not samples:
        warnings.append("No valid calibration samples were produced.")
    elif len(cal.identities) == 1:
        warnings.append("All calibration samples come from one identity; they are strongly correlated.")
    if samples:
        warnings.append(
            "Samples from the same identity (or video) are correlated and are not independent draws. "
            f"Samples per identity: {cal.identity_counts}"
        )
    return BuildReport(calibration_set=cal, skipped=skipped, warnings=warnings)


def build_from_directory(
    calibration_dir: Optional[Path],
    enrollment: EnrollmentDB,
    model=None,
    detector=None,
) -> BuildReport:
    """Build a calibration set from images using the existing Step 2/3/4 pipeline.

    Folder layout: <calibration_dir>/<identity_id>/<image files>. Each subfolder
    name is a pseudonymous ID of ONE calibration person. Use IDs, not real names.
    Images are used as captured (no enhancement). Images with no face, several
    faces, or any error are skipped and reported. Quality categories come from
    Step 4 on the detected face crop.
    """
    root = Path(calibration_dir or config.CALIBRATION_DIR)
    if not root.is_dir():
        raise CalibrationError(f"Calibration folder not found: {root}")

    inputs: List[CalibrationInput] = []
    skipped: List[Tuple[str, str]] = []
    for person_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        images = sorted(p for p in person_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        for n, path in enumerate(images, 1):
            sid = f"{person_dir.name}_{n:04d}"
            emb = extract_embeddings(path, model=model, detector=detector)
            if not emb.ok:
                skipped.append((sid, emb.error))
                continue
            if len(emb.faces) != 1:
                skipped.append((sid, f"{len(emb.faces)} faces found; exactly one is required"))
                continue
            category = None
            try:
                crop = crop_face_region(load_image(path), emb.faces[0])
                if crop is not None:
                    q = assess_image_quality(crop, color_order="RGB")
                    category = q.category if q.ok else None
            except Exception as exc:
                logger.warning("Quality unavailable for %s: %s", sid, exc)
            inputs.append(CalibrationInput(sid, person_dir.name, emb.embeddings[0], category))

    report = build_calibration_set(inputs, enrollment)
    report.skipped = skipped + report.skipped
    return report


# ----------------------------------------------------------------- storage
def save_calibration(cal: CalibrationSet, path: Optional[Path] = None) -> Path:
    """Write the calibration set as JSON (atomic replace). Local only.

    Raises:
        CalibrationError: If the set is empty.
    """
    if len(cal) == 0:
        raise CalibrationError("Refusing to save an empty calibration set.")
    path = Path(path or config.CONFORMAL["calibration_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "score_definition": SCORE_DEFINITION,
        "metadata": cal.metadata,
        "samples": [
            {
                "sample_id": s.sample_id,
                "identity": s.identity,
                "max_similarity": s.max_similarity,
                "nonconformity_score": s.nonconformity_score,
                "quality_category": s.quality_category,
            }
            for s in cal.samples
        ],
    }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default), encoding="utf-8")
    os.replace(tmp, path)
    return path


def _json_default(obj):
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    raise TypeError(f"Cannot serialise {type(obj).__name__}")


def load_calibration(path: Optional[Path] = None) -> CalibrationSet:
    """Load and validate a calibration file.

    Raises:
        CalibrationError: If the file is missing, unreadable, or any record is invalid.
    """
    path = Path(path or config.CONFORMAL["calibration_file"])
    if not path.is_file():
        raise CalibrationError(f"No calibration file found at {path}. Run calibration first.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CalibrationError(f"Calibration file {path} is unreadable: {exc}") from exc

    if not isinstance(payload, dict):
        raise CalibrationError("Calibration file must contain a JSON object.")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise CalibrationError(f"Unsupported calibration schema version: {payload.get('schema_version')!r}.")
    if payload.get("score_definition") != SCORE_DEFINITION:
        raise CalibrationError("Calibration file uses a different score definition and cannot be used.")
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict) or not metadata.get("enrollment_fingerprint"):
        raise CalibrationError("Calibration metadata is missing or has no enrollment fingerprint.")
    raw = payload.get("samples")
    if not isinstance(raw, list) or not raw:
        raise CalibrationError("Calibration file has no samples.")

    samples: List[CalibrationSample] = []
    ids: set = set()
    for i, rec in enumerate(raw):
        try:
            sid, identity = rec["sample_id"], rec["identity"]
            sim, score = rec["max_similarity"], rec["nonconformity_score"]
            cat = rec.get("quality_category")
            if not isinstance(sid, str) or not sid or not isinstance(identity, str) or not identity.strip():
                raise CalibrationError("sample_id and identity must be non-empty strings")
            if isinstance(sim, bool) or isinstance(score, bool):
                raise CalibrationError("scores must be numbers")
            sim, score = nonconformity_from_similarity(sim), nonconformity_from_similarity(score)
            if sim != score:
                raise CalibrationError("nonconformity_score does not match the score definition")
            if cat is not None and cat not in QUALITY_CATEGORIES:
                raise CalibrationError(f"invalid quality category {cat!r}")
            if sid in ids:
                raise CalibrationError("duplicate sample_id")
            ids.add(sid)
        except (KeyError, TypeError, AttributeError) as exc:
            raise CalibrationError(f"Calibration record {i} is malformed: {exc!r}") from exc
        except CalibrationError as exc:
            raise CalibrationError(f"Calibration record {i} is invalid: {exc}") from exc
        samples.append(CalibrationSample(sid, identity.strip(), sim, score, cat))
    return CalibrationSet(samples=samples, metadata=metadata)


# --------------------------------------------------------- query on images
def evaluate_image(
    image: ImageInput,
    cal: CalibrationSet,
    enrollment: EnrollmentDB,
    model=None,
    detector=None,
    modes: Sequence[str] = (POOLED,),
) -> Tuple[List[Tuple[Face, Optional[str], Dict[str, ConformalResult]]], Optional[str]]:
    """Detect faces, embed them, and return conformal p-values for each face.

    The query is processed exactly like calibration images: original crop, no
    enhancement, Step 4 quality on the crop. In "quality" mode the face's own
    quality category selects the calibration subset. Pass modes=("pooled",
    "quality") to get both for comparison.

    Returns:
        (list of (face, quality_category, {mode: ConformalResult}), error or None).
        An image with no face gives ([], error message).
    """
    emb = extract_embeddings(image, model=model, detector=detector)
    if not emb.ok:
        return [], emb.error
    try:
        pil = load_image(image)
    except (FileNotFoundError, ValueError) as exc:
        return [], str(exc)

    out = []
    for face, vec in zip(emb.faces, emb.embeddings):
        category = None
        crop = crop_face_region(pil, face)
        if crop is not None:
            q = assess_image_quality(crop, color_order="RGB")
            category = q.category if q.ok else None
        results = {m: cal.evaluate_embedding(vec, enrollment, m, category) for m in modes}
        out.append((face, category, results))
    return out, None

# --------------------------------------------------------------------- CLI
def _print_summary(cal: CalibrationSet) -> None:
    print(f"Calibration samples: {len(cal)}   identities: {len(cal.identities)}")
    print(f"By quality category: {cal.counts_by_category()}")
    print(f"Samples needed per set for alpha={config.CONFORMAL['alpha']}: {required_samples()}")
    print(f"Score definition: {SCORE_DEFINITION}")
    print(f"Gallery: {cal.metadata.get('num_enrolled_identities')} identities, "
          f"{cal.metadata.get('num_enrolled_samples')} samples, model {cal.metadata.get('embedding_model')}")


def _print_result(res: ConformalResult, indent: str = "  ") -> None:
    if not res.ok:
        print(f"{indent}[{res.mode}] No p-value: {res.error}")
        return
    cat = f", category {res.quality_category}" if res.quality_category else ""
    print(f"{indent}[{res.mode}{cat}] p = {res.p_value:.4f}  (n = {res.n_calibration}, smallest possible p = {res.min_possible_p:.4f})")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Conformal calibration for open-set recognition (local, CPU).")
    sub = parser.add_subparsers(dest="command", required=True)
    p_build = sub.add_parser("build", help="Build calibration scores from <dir>/<identity_id>/<images>")
    p_build.add_argument("--images-dir", default=None, help="Default: data\\calibration")
    sub.add_parser("summary", help="Show the stored calibration set")
    p_q = sub.add_parser("pvalue", help="Conformal p-value for each face in an image")
    p_q.add_argument("image_path")
    p_q.add_argument("--mode", choices=[POOLED, QUALITY, "both"], default="both")
    args = parser.parse_args()

    try:
        if args.command == "build":
            report = build_from_directory(Path(args.images_dir) if args.images_dir else None, load_enrollment())
            print(f"Valid calibration samples: {len(report.calibration_set)}   skipped: {len(report.skipped)}")
            for sid, why in report.skipped:
                print(f"  skipped {sid}: {why}")
            for w in report.warnings:
                print(f"Warning: {w}")
            if len(report.calibration_set):
                print(f"Saved to {save_calibration(report.calibration_set)}")
                _print_summary(report.calibration_set)
        elif args.command == "summary":
            _print_summary(load_calibration())
        else:
            calset, gallery = load_calibration(), load_enrollment()
            modes = (POOLED, QUALITY) if args.mode == "both" else (args.mode,)
            faces, err = evaluate_image(args.image_path, calset, gallery, modes=modes)
            if err:
                print(f"Error: {err}")
            for n, (face, cat, results) in enumerate(faces, 1):
                print(f"Face {n}: quality category {cat}")
                for res in results.values():
                    _print_result(res)
                print(f"  {INTERPRETATION_NOTE}")
    except (CalibrationError, EnrollmentError) as exc:
        print(f"Error: {exc}")
