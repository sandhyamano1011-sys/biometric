"""Open-set face recognition: "is this a known candidate, or someone unknown?"

Closed-set vs open-set:
    Closed-set recognition assumes every visitor is enrolled, so it simply
    returns the closest enrolled person. That is wrong whenever a stranger shows
    up, because a stranger also has a "closest" enrolled face.
    Open-set recognition allows the answer "none of the enrolled people".

How this module decides (all outcomes are PROVISIONAL):
    1. Validate the query embedding (512 numbers, finite, not all zero) and
       L2-normalise it.
    2. Validate and clean the enrollment records (bad rows are skipped and
       counted, never silently used).
    3. Score every enrolled identity with cosine similarity. With several
       samples per identity, the identity's score is its BEST sample.
    4. Compare the best score with the configurable provisional threshold:
           KNOWN_CANDIDATE    best score >= threshold
           UNKNOWN_CANDIDATE  best score <  threshold
           INSUFFICIENT_DATA  no valid query, no usable enrollment data, or no
                              valid threshold, so no comparison was made

What the outcomes do NOT mean:
    - KNOWN_CANDIDATE is not proof of identity. It says only that the best
      cosine similarity reached a hand-set number. The threshold is NOT
      scientifically validated, so no false-acceptance or false-rejection rate
      can be claimed from it. FaceNet similarity scores vary with lighting,
      pose, image quality, the number of enrolled people and the camera.
    - UNKNOWN_CANDIDATE is not proof that the person is a stranger. A poor image
      can lower the score of a person who is enrolled. Image quality is reported
      next to the result as context only. It never changes the outcome.
    - No conformal p-values, calibration, or accept/reject decisions are made
      here. Those belong to later steps.

Reused from earlier steps: FaceNet embeddings and enrollment storage (Step 3),
face detection (Step 2) and image quality measurements (Step 4). This module
only reads the enrollment file. It never changes it.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

import config
from modules.face_detection import Face, ImageInput, load_image
from modules.face_recognition import (
    EMBEDDING_DIM,
    EnrollmentDB,
    EnrollmentError,
    compare_to_enrolled,
    extract_embeddings,
    load_enrollment,
    normalize_embedding,
)
from modules.image_quality import MODERATE, POOR, assess_image_quality, crop_face_region

logger = logging.getLogger(__name__)

KNOWN_CANDIDATE = "KNOWN_CANDIDATE"
UNKNOWN_CANDIDATE = "UNKNOWN_CANDIDATE"
INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


# ------------------------------------------------------------- result types
class EmbeddingValidationError(ValueError):
    """The query embedding is unusable (wrong size, NaN/inf, or zero vector)."""


@dataclass
class CandidateScore:
    """Similarity of the query to one enrolled identity."""

    label: str
    score: float  # best cosine similarity over this identity's samples
    num_samples: int  # how many enrolled samples this identity has


@dataclass
class OpenSetResult:
    """Provisional open-set outcome for one query embedding.

    Attributes:
        outcome: KNOWN_CANDIDATE, UNKNOWN_CANDIDATE or INSUFFICIENT_DATA.
        best_candidate: Highest-scoring enrolled label. For UNKNOWN_CANDIDATE it
            is only the closest enrolled identity, not a match. None when
            outcome is INSUFFICIENT_DATA.
        best_score: Cosine similarity of the best candidate.
        candidates: All identities, highest score first (best candidate first).
        threshold: Provisional threshold used (None if unavailable).
        provisional: Always True in this step.
        threshold_validated: Always False in this step.
        reason: Plain-language explanation of the outcome.
        warnings: Extra cautions (skipped records, ambiguity, image quality...).
        skipped_records: Enrollment rows ignored because they were unusable.
        quality_category: Step 4 category of the query image, if it was measured.
            Context only. It never affects the outcome.
    """

    outcome: str = INSUFFICIENT_DATA
    best_candidate: Optional[str] = None
    best_score: Optional[float] = None
    candidates: List[CandidateScore] = field(default_factory=list)
    threshold: Optional[float] = None
    provisional: bool = True
    threshold_validated: bool = False
    reason: str = ""
    warnings: List[str] = field(default_factory=list)
    skipped_records: int = 0
    num_enrolled_identities: int = 0
    num_enrolled_samples: int = 0
    quality_category: Optional[str] = None

    @property
    def other_candidates(self) -> List[CandidateScore]:
        """Every identity except the best one, highest score first."""
        return self.candidates[1:]

    @property
    def is_known_candidate(self) -> bool:
        return self.outcome == KNOWN_CANDIDATE


# ------------------------------------------------------------- validation
def validate_embedding(embedding, expected_dim: int = EMBEDDING_DIM) -> np.ndarray:
    """Check a query embedding and return it L2-normalised (float32, shape (512,)).

    Accepts shape (512,) or (1, 512).

    Raises:
        EmbeddingValidationError: Wrong type, wrong dimension, NaN/inf, or zero vector.
    """
    if embedding is None:
        raise EmbeddingValidationError("Embedding is missing (None).")
    try:
        vec = np.asarray(embedding, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise EmbeddingValidationError(f"Embedding is not a numeric array: {exc}") from exc
    if vec.size == 0:
        raise EmbeddingValidationError("Embedding is empty.")
    if vec.ndim == 2 and vec.shape[0] == 1:
        vec = vec[0]
    if vec.ndim != 1 or vec.shape[0] != expected_dim:
        raise EmbeddingValidationError(
            f"Embedding must have exactly {expected_dim} dimensions, got shape {vec.shape}."
        )
    if not np.all(np.isfinite(vec)):
        raise EmbeddingValidationError("Embedding contains NaN or infinite values.")
    if float(np.linalg.norm(vec)) == 0.0:
        raise EmbeddingValidationError("Embedding is a zero vector.")
    return normalize_embedding(vec)


def clean_enrollment(db) -> Tuple[Optional[EnrollmentDB], int, List[str]]:
    """Check enrollment records and keep only the usable ones.

    Rows that are NaN/inf, all zero, or have a blank label are skipped and
    counted. Remaining rows are L2-normalised again so every comparison uses
    unit vectors.

    Returns:
        (clean_db or None, number_skipped, warnings). clean_db is None when the
        database is unusable as a whole (wrong type or shape, mismatched lengths,
        incompatible dimension, or no valid rows).
    """
    warnings: List[str] = []
    if db is None:
        return None, 0, ["Enrollment database is missing."]
    try:
        embeddings = np.asarray(db.embeddings, dtype=np.float32)
        labels = [str(x) for x in db.labels]
    except Exception as exc:
        return None, 0, [f"Enrollment records are unreadable: {exc}"]
    if embeddings.size == 0 or len(labels) == 0:
        return None, 0, ["Enrollment database is empty."]
    if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_DIM:
        return None, 0, [
            f"Enrollment embeddings are incompatible: expected (N, {EMBEDDING_DIM}), got {embeddings.shape}."
        ]
    if len(labels) != len(embeddings):
        return None, 0, ["Enrollment labels and embeddings differ in length."]

    finite = np.all(np.isfinite(embeddings), axis=1)
    safe = np.where(finite[:, None], embeddings, 0.0)
    nonzero = np.linalg.norm(safe, axis=1) > 0
    labelled = np.array([bool(lab.strip()) for lab in labels])
    keep = finite & nonzero & labelled
    skipped = int((~keep).sum())
    if skipped:
        warnings.append(f"{skipped} unusable enrollment record(s) were skipped (NaN/inf, zero vector or blank label).")
    if not keep.any():
        return None, skipped, warnings + ["No usable enrollment records remain."]

    kept = embeddings[keep]
    kept = kept / np.linalg.norm(kept, axis=1, keepdims=True)
    model = getattr(db, "model", "")
    if model and model != config.RECOGNITION["pretrained"]:
        warnings.append(
            f"Enrollment was made with model '{model}' but this project uses "
            f"'{config.RECOGNITION['pretrained']}'. Embeddings from different models are not comparable."
        )
    return (
        EnrollmentDB(embeddings=kept.astype(np.float32), labels=[l for l, k in zip(labels, keep) if k], model=model),
        skipped,
        warnings,
    )


def _valid_threshold(threshold) -> Optional[float]:
    """Return the threshold as a float in [-1, 1], or None if it is unusable."""
    try:
        value = float(threshold)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) and -1.0 <= value <= 1.0 else None


# --------------------------------------------------------------- the decision
def recognize_embedding(
    query_embedding,
    enrollment: Optional[EnrollmentDB] = None,
    enrollment_path: Optional[Path] = None,
    threshold: Optional[float] = "from_config",  # type: ignore[assignment]
    quality_category: Optional[str] = None,
) -> OpenSetResult:
    """Provisional open-set decision for one FaceNet embedding. Never raises.

    Args:
        query_embedding: 512-d vector, shape (512,) or (1, 512).
        enrollment: Loaded enrollment data. If None, it is read from
            `enrollment_path` (default: the project's enrollment file).
        enrollment_path: Where to read enrollment data when `enrollment` is None.
        threshold: Provisional cosine-similarity threshold. By default read from
            config.OPEN_SET["provisional_threshold"]. A score AT or above it gives
            KNOWN_CANDIDATE.
        quality_category: Optional Step 4 category (GOOD/MODERATE/POOR) of the
            query image. Used only to add a caution. It never changes the outcome.

    Returns:
        OpenSetResult, always labelled provisional.
    """
    result = OpenSetResult(quality_category=quality_category)

    if threshold == "from_config":
        threshold = config.OPEN_SET["provisional_threshold"]
    result.threshold = _valid_threshold(threshold)

    # 1. query embedding
    try:
        query = validate_embedding(query_embedding)
    except EmbeddingValidationError as exc:
        result.reason = f"No valid query embedding: {exc} No comparison was made."
        return result

    # 2. enrollment data (read-only)
    if enrollment is None:
        try:
            enrollment = load_enrollment(enrollment_path)
        except EnrollmentError as exc:
            result.reason = f"No usable enrollment data: {exc} No comparison was made."
            return result
    clean, skipped, notes = clean_enrollment(enrollment)
    result.skipped_records = skipped
    result.warnings.extend(notes)
    if clean is None:
        result.reason = f"No usable enrollment data: {' '.join(notes)} No comparison was made."
        return result

    if result.threshold is None:
        result.reason = "No valid provisional threshold is configured (need a number from -1 to 1). No decision was made."
        return result

    # 3. score every identity (Step 3 helper: best sample per identity, sorted)
    comparison = compare_to_enrolled(query, clean, threshold=None)
    if not comparison.ok:  # should not happen after validation
        result.reason = f"Comparison failed: {comparison.error}"
        return result
    counts = {lab: clean.labels.count(lab) for lab in comparison.scores}
    result.candidates = [CandidateScore(lab, float(s), counts[lab]) for lab, s in comparison.scores.items()]
    result.num_enrolled_identities = len(result.candidates)
    result.num_enrolled_samples = len(clean.labels)
    best = result.candidates[0]
    result.best_candidate, result.best_score = best.label, best.score

    # 4. provisional threshold
    above = [c.label for c in result.candidates if c.score >= result.threshold]
    if best.score >= result.threshold:
        result.outcome = KNOWN_CANDIDATE
        result.reason = (
            f"PROVISIONAL: best score {best.score:.4f} for '{best.label}' is at or above the provisional "
            f"threshold {result.threshold}. This is a candidate, not proof of identity."
        )
        if len(above) > 1:
            result.warnings.append(
                f"Ambiguous: {len(above)} identities reach the threshold ({', '.join(above)}). "
                "The top score alone should not be trusted."
            )
    else:
        result.outcome = UNKNOWN_CANDIDATE
        result.reason = (
            f"PROVISIONAL: best score {best.score:.4f} (closest enrolled: '{best.label}') is below the "
            f"provisional threshold {result.threshold}. The person may be unenrolled, or the image may be "
            "poor. This does not prove either."
        )

    if quality_category in (MODERATE, POOR):
        result.warnings.append(
            f"Image quality is {quality_category}. A low similarity can come from poor image quality "
            "rather than an unenrolled person. Quality did not change the outcome."
        )
    result.warnings.append("The threshold is an unvalidated placeholder. No error rate is implied.")
    return result


def recognize_image(
    image: ImageInput,
    model=None,
    detector=None,
    enrollment: Optional[EnrollmentDB] = None,
    enrollment_path: Optional[Path] = None,
    threshold: Optional[float] = "from_config",  # type: ignore[assignment]
    include_quality_context: bool = True,
) -> List[Tuple[Optional[Face], OpenSetResult]]:
    """Detect every face in an image and give each one a provisional open-set result.

    Uses Step 3 `extract_embeddings` (MTCNN + FaceNet). If the image is bad, has
    no face, or the model fails, one (None, INSUFFICIENT_DATA result) is returned.

    Args:
        include_quality_context: Measure Step 4 quality of each face crop and
            attach it as context. It never affects the outcome.
    """
    emb = extract_embeddings(image, model=model, detector=detector)
    if not emb.ok:
        return [(None, OpenSetResult(reason=f"No valid query embedding: {emb.error} No comparison was made."))]

    # Load enrollment once for all faces.
    if enrollment is None:
        try:
            enrollment = load_enrollment(enrollment_path)
        except EnrollmentError as exc:
            msg = f"No usable enrollment data: {exc} No comparison was made."
            return [(f, OpenSetResult(reason=msg)) for f in emb.faces]

    categories: List[Optional[str]] = [None] * len(emb.faces)
    if include_quality_context:
        try:
            pil = load_image(image)
            for i, face in enumerate(emb.faces):
                crop = crop_face_region(pil, face)
                if crop is not None:
                    q = assess_image_quality(crop, color_order="RGB")
                    categories[i] = q.category if q.ok else None
        except Exception as exc:  # context only, never block recognition
            logger.warning("Quality context unavailable: %s", exc)

    return [
        (face, recognize_embedding(vec, enrollment=enrollment, threshold=threshold, quality_category=cat))
        for face, vec, cat in zip(emb.faces, emb.embeddings, categories)
    ]


# --------------------------------------------------------------------- CLI
def _print_result(res: OpenSetResult, indent: str = "  ") -> None:
    note = "no comparison made" if res.outcome == INSUFFICIENT_DATA else f"threshold {res.threshold} is not validated"
    print(f"{indent}Outcome: {res.outcome}  (PROVISIONAL, {note})")
    print(f"{indent}Reason: {res.reason}")
    if res.candidates:
        print(f"{indent}Scores (best sample per identity):")
        for c in res.candidates:
            print(f"{indent}  {c.label}: {c.score:.4f}  ({c.num_samples} sample(s))")
    if res.quality_category:
        print(f"{indent}Image quality (context only): {res.quality_category}")
    for w in res.warnings:
        print(f"{indent}Warning: {w}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Provisional open-set face recognition (local, CPU).")
    parser.add_argument("image_path")
    parser.add_argument("--threshold", type=float, help="Provisional threshold (default from config.py)")
    args = parser.parse_args()

    kwargs = {} if args.threshold is None else {"threshold": args.threshold}
    for i, (face, res) in enumerate(recognize_image(args.image_path, **kwargs), 1):
        if face is not None:
            print(f"Face {i}: box={tuple(round(v) for v in face.box)}")
        _print_result(res)
