"""Face recognition with FaceNet (InceptionResnetV1, facenet-pytorch).

What this module does:
    1. Finds faces with the Step 2 detector (modules.face_detection).
    2. Turns each face into a 512-number "embedding" with FaceNet.
    3. Stores enrollment embeddings locally and compares new faces to them.

What it does NOT do (later steps): quality checks, open-set rejection of
unknown people, conformal calibration, or final accept/reject decisions.
Results here are PROVISIONAL similarity scores, not identity decisions.

Privacy: everything stays on this machine. Only embeddings and the identity
label you supply are saved. No images, file paths, or timestamps are stored.

Storage format: a single NumPy ".npz" file (data/enrollment/enrollment_db.npz)
holding three plain arrays, loaded with allow_pickle=False (no code execution):
    embeddings : float32, shape (N, 512), each row L2-normalised
    labels     : unicode strings, shape (N,), one label per row
    model      : the name of the pretrained weights used (e.g. "vggface2")

First use note: the pretrained "vggface2" weights (about 100 MB) are downloaded
once by facenet-pytorch from its GitHub release and cached by PyTorch (under
%USERPROFILE%\\.cache\\torch\\checkpoints). After that, everything runs offline.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image

import config
from modules.face_detection import (
    Face,
    ImageInput,
    create_detector,
    detect_faces,
    load_image,
)

logger = logging.getLogger(__name__)

EMBEDDING_DIM: int = config.RECOGNITION["embedding_dim"]
MAX_LABEL_LENGTH = 100


# ----------------------------------------------------------------- errors
class RecognitionError(Exception):
    """Base class for problems raised by the low-level helpers."""


class ModelLoadError(RecognitionError):
    """The FaceNet model could not be created or its weights loaded."""


class EnrollmentError(RecognitionError):
    """The enrollment file is missing, unreadable, or invalid."""


# ------------------------------------------------------------ result types
@dataclass
class EmbeddingResult:
    """Embeddings for the faces found in one image.

    Attributes:
        embeddings: Array of shape (num_faces, 512), L2-normalised.
        faces: The matching Step 2 detections (same order as embeddings).
        error: None on success, otherwise a short message.
    """

    embeddings: np.ndarray = field(default_factory=lambda: np.zeros((0, EMBEDDING_DIM), dtype=np.float32))
    faces: List[Face] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass
class EnrollmentDB:
    """Enrolled embeddings loaded from disk."""

    embeddings: np.ndarray  # (N, 512)
    labels: List[str]  # length N
    model: str = ""

    @property
    def identities(self) -> List[str]:
        """Unique identity labels, in first-seen order."""
        return list(dict.fromkeys(self.labels))


@dataclass
class EnrollmentResult:
    """Outcome of enrolling one face image."""

    label: str = ""
    num_embeddings_for_label: int = 0
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass
class ComparisonResult:
    """Similarity of one query embedding to every enrolled identity.

    PROVISIONAL: the highest score is not a verified identity. The query may
    be someone who was never enrolled. Open-set handling comes in a later step.

    Attributes:
        scores: {label: best cosine similarity over that label's embeddings},
            sorted from highest to lowest.
        best_label: Label with the highest score (a candidate only).
        best_score: That highest score.
        threshold: The provisional threshold used (None if disabled).
        above_provisional_threshold: best_score >= threshold, or None if no
            threshold is set.
        provisional: Always True in this step.
        threshold_validated: Always False in this step.
    """

    scores: dict = field(default_factory=dict)
    best_label: Optional[str] = None
    best_score: Optional[float] = None
    threshold: Optional[float] = None
    above_provisional_threshold: Optional[bool] = None
    provisional: bool = True
    threshold_validated: bool = False
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


# -------------------------------------------------------------- the model
_default_model = None


def load_model(device: Optional[str] = None):
    """Load the pretrained FaceNet model (InceptionResnetV1, vggface2).

    Args:
        device: "cpu" (default from config.py) or "cuda".

    Returns:
        The model in evaluation mode.

    Raises:
        ModelLoadError: If facenet-pytorch is missing or the weights cannot be
            loaded (for example, no internet on the very first run).
    """
    try:
        from facenet_pytorch import InceptionResnetV1

        model = InceptionResnetV1(
            pretrained=config.RECOGNITION["pretrained"],
            device=device or config.RESOURCE["device"],
        )
        return model.eval()
    except Exception as exc:
        raise ModelLoadError(
            f"Could not load FaceNet '{config.RECOGNITION['pretrained']}' model: {exc}"
        ) from exc


def _get_default_model():
    """Load the shared model on first use, then reuse it."""
    global _default_model
    if _default_model is None:
        _default_model = load_model()
    return _default_model


# ------------------------------------------------------- vector utilities
def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    """Scale an embedding to length 1 (L2 normalisation).

    After this, cosine similarity equals a simple dot product.

    Raises:
        ValueError: If the input is empty, not finite, or all zeros.
    """
    vec = np.asarray(embedding, dtype=np.float32)
    if vec.size == 0:
        raise ValueError("Embedding is empty.")
    if not np.all(np.isfinite(vec)):
        raise ValueError("Embedding contains NaN or infinite values.")
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        raise ValueError("Cannot normalise a zero vector.")
    return (vec / norm).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two embeddings, from -1 to 1.

    1 means same direction (very similar), 0 unrelated, -1 opposite.

    Raises:
        ValueError: If shapes differ or a vector is empty/zero/non-finite.
    """
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    return float(np.dot(normalize_embedding(a), normalize_embedding(b)))


# ------------------------------------------------------ embedding creation
def crop_face(image: Image.Image, face: Face) -> np.ndarray:
    """Cut a detected face out of an image and prepare it for FaceNet.

    Resizes to 160 x 160 and scales pixels with FaceNet's fixed standardisation
    ((pixel - 127.5) / 128).

    Returns:
        Float32 array of shape (3, 160, 160).
    """
    size = config.RECOGNITION["input_size"]
    x1, y1, x2, y2 = face.box
    left, top = max(0, int(round(x1))), max(0, int(round(y1)))
    right, bottom = min(image.width, int(round(x2))), min(image.height, int(round(y2)))
    if right <= left or bottom <= top:
        raise ValueError(f"Face box {face.box} is outside the image.")
    crop = image.crop((left, top, right, bottom)).resize((size, size), Image.BILINEAR)
    arr = np.asarray(crop, dtype=np.float32)  # H x W x 3
    arr = (arr - 127.5) / 128.0
    return np.transpose(arr, (2, 0, 1))


def embed_crops(crops: np.ndarray, model=None) -> np.ndarray:
    """Run prepared face crops through FaceNet.

    Args:
        crops: Float32 array of shape (N, 3, 160, 160) from crop_face().
        model: A FaceNet model. Loaded automatically if None.

    Returns:
        Array of shape (N, 512), each row L2-normalised.

    Raises:
        ModelLoadError: If the model cannot be loaded.
        RecognitionError: If the model output is not (N, 512).
    """
    import torch

    net = model if model is not None else _get_default_model()
    with torch.no_grad():
        out = net(torch.from_numpy(np.ascontiguousarray(crops)))
    emb = out.detach().cpu().numpy().astype(np.float32)
    if emb.ndim != 2 or emb.shape != (len(crops), EMBEDDING_DIM):
        raise RecognitionError(
            f"Expected embeddings of shape ({len(crops)}, {EMBEDDING_DIM}), got {emb.shape}."
        )
    return np.stack([normalize_embedding(row) for row in emb])


def extract_embeddings(
    image: ImageInput,
    model=None,
    detector=None,
    min_confidence: Optional[float] = None,
) -> EmbeddingResult:
    """Detect faces in an image and compute one 512-d embedding per face.

    Uses the Step 2 detector, so invalid paths, corrupt images and images with
    no face come back as an EmbeddingResult with `error` set (never an exception).

    Args:
        image: File path, RGB NumPy array, or PIL image.
        model: Optional FaceNet model (loaded on first use if None).
        detector: Optional MTCNN detector from modules.face_detection.
        min_confidence: Optional detection confidence cut-off.
    """
    detection = detect_faces(image, detector=detector, min_confidence=min_confidence)
    if not detection.ok:
        return EmbeddingResult(error=detection.error)
    if detection.num_faces == 0:
        return EmbeddingResult(error="No face detected in the image.")

    try:
        pil = load_image(image)
        crops = np.stack([crop_face(pil, f) for f in detection.faces])
        embeddings = embed_crops(crops, model=model)
    except RecognitionError as exc:
        return EmbeddingResult(error=str(exc))
    except Exception as exc:
        logger.error("Embedding failed: %s", exc)
        return EmbeddingResult(error=f"Embedding failed: {exc}")
    return EmbeddingResult(embeddings=embeddings, faces=list(detection.faces))


# ---------------------------------------------------------------- storage
def _clean_label(label: str) -> str:
    """Validate an identity label (the only personal data we store)."""
    if not isinstance(label, str) or not label.strip():
        raise ValueError("Identity label must be a non-empty string.")
    label = label.strip()
    if len(label) > MAX_LABEL_LENGTH:
        raise ValueError(f"Identity label is longer than {MAX_LABEL_LENGTH} characters.")
    return label


def save_enrollment(db: EnrollmentDB, path: Optional[Path] = None) -> Path:
    """Write the enrollment database to disk (local only, safe replace)."""
    path = Path(path or config.RECOGNITION["enrollment_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(
        tmp,
        embeddings=np.asarray(db.embeddings, dtype=np.float32).reshape(-1, EMBEDDING_DIM),
        labels=np.array(db.labels, dtype=str),
        model=np.array(db.model or config.RECOGNITION["pretrained"], dtype=str),
    )
    os.replace(tmp, path)  # never leaves a half-written file
    return path


def load_enrollment(path: Optional[Path] = None) -> EnrollmentDB:
    """Load previously stored enrollment data.

    Raises:
        EnrollmentError: If the file is missing, corrupt, or malformed.
    """
    path = Path(path or config.RECOGNITION["enrollment_file"])
    if not path.is_file():
        raise EnrollmentError(f"No enrollment data found at {path}. Enroll someone first.")
    try:
        with np.load(path, allow_pickle=False) as data:
            embeddings = np.asarray(data["embeddings"], dtype=np.float32)
            labels = [str(x) for x in data["labels"]]
            model = str(data["model"]) if "model" in data.files else ""
    except Exception as exc:
        raise EnrollmentError(f"Enrollment file {path} is unreadable: {exc}") from exc

    if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_DIM:
        raise EnrollmentError(f"Enrollment embeddings have bad shape {embeddings.shape}.")
    if len(labels) != len(embeddings):
        raise EnrollmentError("Enrollment labels and embeddings do not match in length.")
    return EnrollmentDB(embeddings=embeddings, labels=labels, model=model)


def enroll_person(
    label: str,
    image: ImageInput,
    model=None,
    detector=None,
    enrollment_path: Optional[Path] = None,
    allow_multiple_faces: bool = False,
) -> EnrollmentResult:
    """Add one face from an image to the local enrollment database.

    A person can be enrolled several times (different photos) under one label.

    Args:
        label: Identity name or ID you choose. Use an ID instead of a real name
            if you want to store less personal information.
        image: File path, RGB NumPy array, or PIL image.
        allow_multiple_faces: By default an image with more than one face is
            rejected, so the wrong person is never enrolled by accident. If True,
            the highest-confidence face is used.
    """
    try:
        label = _clean_label(label)
    except ValueError as exc:
        return EnrollmentResult(error=str(exc))

    result = extract_embeddings(image, model=model, detector=detector)
    if not result.ok:
        return EnrollmentResult(label=label, error=result.error)

    index = 0
    if len(result.faces) > 1:
        if not allow_multiple_faces:
            return EnrollmentResult(
                label=label,
                error=f"{len(result.faces)} faces found; enrollment needs exactly one "
                "(or pass allow_multiple_faces=True to use the most confident face).",
            )
        index = int(np.argmax([f.confidence for f in result.faces]))

    path = Path(enrollment_path or config.RECOGNITION["enrollment_file"])
    try:
        try:
            db = load_enrollment(path)
        except EnrollmentError:
            if path.is_file():
                raise  # exists but corrupt: do not overwrite silently
            db = EnrollmentDB(np.zeros((0, EMBEDDING_DIM), np.float32), [], config.RECOGNITION["pretrained"])
        db.embeddings = np.vstack([db.embeddings, result.embeddings[index : index + 1]])
        db.labels.append(label)
        save_enrollment(db, path)
    except (EnrollmentError, OSError) as exc:
        return EnrollmentResult(label=label, error=str(exc))
    return EnrollmentResult(label=label, num_embeddings_for_label=db.labels.count(label))


# ------------------------------------------------------------- comparison
def compare_to_enrolled(
    query_embedding: np.ndarray,
    db: EnrollmentDB,
    threshold: Optional[float] = "from_config",  # type: ignore[assignment]
) -> ComparisonResult:
    """Compare one query embedding with every enrolled identity.

    For each identity the score is the highest cosine similarity among that
    identity's stored embeddings.

    The result is PROVISIONAL. The best-scoring identity is only a candidate:
    an unknown person always has some "closest" enrolled face.

    Args:
        query_embedding: 512-d vector (normalised internally).
        db: Enrollment data from load_enrollment().
        threshold: Provisional cut-off. By default read from config.py.
            Pass None to disable the flag.
    """
    if threshold == "from_config":
        threshold = config.RECOGNITION["provisional_threshold"]
    if db is None or len(db.labels) == 0:
        return ComparisonResult(threshold=threshold, error="Enrollment database is empty.")
    try:
        query = normalize_embedding(query_embedding)
        if query.shape != (EMBEDDING_DIM,):
            raise ValueError(f"Query must have shape ({EMBEDDING_DIM},), got {query.shape}.")
        sims = db.embeddings @ query  # stored rows are already unit length
    except ValueError as exc:
        return ComparisonResult(threshold=threshold, error=str(exc))

    best: dict = {}
    for lab, s in zip(db.labels, sims):
        best[lab] = max(float(s), best.get(lab, -2.0))
    scores = dict(sorted(best.items(), key=lambda kv: kv[1], reverse=True))
    best_label, best_score = next(iter(scores.items()))
    return ComparisonResult(
        scores=scores,
        best_label=best_label,
        best_score=best_score,
        threshold=threshold,
        above_provisional_threshold=None if threshold is None else best_score >= threshold,
    )


def compare_image_to_enrolled(
    image: ImageInput,
    model=None,
    detector=None,
    enrollment_path: Optional[Path] = None,
    threshold: Optional[float] = "from_config",  # type: ignore[assignment]
) -> List[Tuple[Face, ComparisonResult]]:
    """Detect every face in an image and compare each one to the enrollment data.

    Returns:
        A list of (face, ComparisonResult). If something fails before any face
        can be compared, the list holds one (None, ComparisonResult-with-error).
    """
    emb = extract_embeddings(image, model=model, detector=detector)
    if not emb.ok:
        return [(None, ComparisonResult(error=emb.error))]
    try:
        db = load_enrollment(enrollment_path)
    except EnrollmentError as exc:
        return [(None, ComparisonResult(error=str(exc)))]
    return [(f, compare_to_enrolled(e, db, threshold)) for f, e in zip(emb.faces, emb.embeddings)]


# ------------------------------------------------------------------- CLI
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="FaceNet enrollment and comparison (local, CPU).")
    sub = parser.add_subparsers(dest="command", required=True)
    p_enroll = sub.add_parser("enroll", help="Enroll one face under an identity label")
    p_enroll.add_argument("label")
    p_enroll.add_argument("image_path")
    p_cmp = sub.add_parser("compare", help="Compare faces in an image to enrolled identities")
    p_cmp.add_argument("image_path")
    sub.add_parser("list", help="List enrolled identities")
    args = parser.parse_args()

    if args.command == "enroll":
        r = enroll_person(args.label, args.image_path)
        print(f"Error: {r.error}" if not r.ok else f"Enrolled '{r.label}' ({r.num_embeddings_for_label} embedding(s) for this label).")
    elif args.command == "list":
        try:
            d = load_enrollment()
            for ident in d.identities:
                print(f"{ident}: {d.labels.count(ident)} embedding(s)")
        except EnrollmentError as e:
            print(f"Error: {e}")
    else:
        for i, (face, cr) in enumerate(compare_image_to_enrolled(args.image_path), 1):
            if not cr.ok:
                print(f"Error: {cr.error}")
                continue
            print(f"Face {i}: box={tuple(round(v) for v in face.box)}  (PROVISIONAL result)")
            for lab, s in cr.scores.items():
                print(f"  {lab}: cosine similarity = {s:.4f}")
            if cr.threshold is not None:
                print(f"  best candidate '{cr.best_label}' is "
                      f"{'above' if cr.above_provisional_threshold else 'below'} "
                      f"the provisional threshold {cr.threshold} (not validated; may be an unknown person)")
