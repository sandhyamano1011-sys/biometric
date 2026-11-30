"""Application services for the Streamlit UI (no Streamlit code here, so it is testable).

Every function reuses the Step 2-10 modules. Nothing here changes thresholds, calibration
results or decisions. It only wires the steps together, validates user input, and protects
local data.

Privacy rules applied here
    - Uploaded images are decoded into memory and never written to disk.
    - Calibration uploads are reduced to scores; only scores are saved (Step 7 format).
    - Logs hold summaries only (Step 8/9/10 loggers): no images, embeddings or file names.
    - Destructive operations need a typed confirmation and MOVE files to data/trash/.
    - No network calls are made by this module.
"""
from __future__ import annotations

import hashlib
import io
import re
import shutil
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

import config
from modules.conformal_calibration import (
    POOLED,
    QUALITY_CATEGORIES,
    CalibrationError,
    CalibrationInput,
    CalibrationSet,
    ConformalResult,
    build_calibration_set,
    build_from_directory,
    enrollment_fingerprint,
    load_calibration,
    required_samples,
    save_calibration,
)
from modules.decision_engine import DecisionInput, DecisionLogger, DecisionResult, RetryState, decide
from modules.face_detection import Face, detect_faces, load_image
from modules.face_recognition import (
    EnrollmentDB,
    EnrollmentError,
    ModelLoadError,
    crop_face,
    embed_crops,
    enroll_person,
    load_enrollment,
)
from modules.image_enhancement import EnhancementResult, enhance_adaptive
from modules.image_quality import QualityResult, assess_image_quality, crop_face_region
from modules.open_set_recognition import OpenSetResult, recognize_embedding
from modules.resource_monitor import (
    ENERGY_NOTE,
    ENERGY_UNAVAILABLE,
    ModelCache,
    PipelineMeasurement,
    ResourceLogger,
    ResourceMonitor,
    ResourcePolicy,
    StageMeasurement,
    check_budget,
    device_info,
)
from modules.sequential_evidence import SequentialLogger


class UploadError(ValueError):
    """An uploaded file was rejected."""


class ModelUnavailable(RuntimeError):
    """The face models could not be loaded."""


class ConfirmationRequired(ValueError):
    """A destructive or overwriting operation was attempted without confirmation."""


# ===================================================================== paths
@dataclass
class DataPaths:
    """Every local file the app reads or writes. Tests point this at a temp folder."""

    enrollment: Path
    calibration: Path
    calibration_images: Path
    test_images: Path
    decision_log: Path
    sequential_log: Path
    resource_log: Path
    trash: Path

    @classmethod
    def default(cls) -> "DataPaths":
        return cls(
            enrollment=Path(config.RECOGNITION["enrollment_file"]),
            calibration=Path(config.CONFORMAL["calibration_file"]),
            calibration_images=Path(config.CALIBRATION_DIR),
            test_images=Path(config.TEST_DIR),
            decision_log=Path(config.DECISION_LOG_FILE),
            sequential_log=Path(config.SEQUENTIAL_LOG_FILE),
            resource_log=Path(config.RESOURCE_LOG_FILE),
            trash=Path(config.TRASH_DIR),
        )

    @classmethod
    def under(cls, root: Path) -> "DataPaths":
        root = Path(root)
        return cls(root / "enrollment" / "enrollment_db.npz", root / "calibration" / "calibration_scores.json",
                   root / "calibration", root / "test", root / "decision_log.jsonl",
                   root / "sequential_evidence_log.jsonl", root / "resource_log.jsonl", root / "trash")


_paths: Optional[DataPaths] = None
_cache: Optional[ModelCache] = None


def get_paths() -> DataPaths:
    return _paths or DataPaths.default()


def set_paths(paths: Optional[DataPaths]) -> None:
    """Override storage locations (tests). None restores the defaults."""
    global _paths
    _paths = paths


# ==================================================================== models
def get_cache() -> ModelCache:
    """One shared model cache per app process: models are loaded once and reused."""
    global _cache
    if _cache is None:
        _cache = ModelCache()
    return _cache


def set_cache(cache: Optional[ModelCache]) -> None:
    """Replace the model cache (tests inject fake models). None resets it."""
    global _cache
    _cache = cache


def get_models() -> Tuple[Any, Any]:
    """Return (facenet_model, mtcnn_detector), loading them on first use.

    Raises:
        ModelUnavailable: with a readable message (e.g. no internet on the first FaceNet download).
    """
    cache = get_cache()
    try:
        return cache.model, cache.detector
    except ModelLoadError as exc:
        raise ModelUnavailable(
            f"{exc}. The FaceNet 'vggface2' weights (about 110 MB) are downloaded once from the facenet-pytorch "
            "GitHub release on first use and then cached locally; check the internet connection for that first run."
        ) from exc
    except Exception as exc:  # ImportError, OSError, RuntimeError from torch
        raise ModelUnavailable(f"Face models could not be loaded: {type(exc).__name__}: {exc}") from exc


def model_status() -> Dict[str, Any]:
    cache = get_cache()
    return {"loaded": sorted(cache.load_records), "load_records": dict(cache.load_records)}


# ==================================================================== uploads
@dataclass
class UploadedImage:
    """A validated upload held in memory. `name` is for display only and is never logged."""

    name: str
    sha256: str
    rgb: np.ndarray
    width: int
    height: int
    size_bytes: int
    image_format: str


_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ -]")


def validate_upload(name: str, data: bytes) -> UploadedImage:
    """Check an uploaded file and decode it to an RGB array (in memory only).

    Checks: extension, size, real file format (content, not just the name), pixel count,
    full decode. EXIF orientation is applied so phone photos are upright.

    Raises:
        UploadError: with a readable reason.
    """
    ui = config.UI
    display = _SAFE_NAME.sub("_", Path(str(name or "upload")).name)[:80] or "upload"
    ext = Path(display).suffix.lower().lstrip(".")
    if ext not in ui["allowed_extensions"]:
        raise UploadError(f"File type '.{ext}' is not allowed. Use: {', '.join(ui['allowed_extensions'])}.")
    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise UploadError("The file is empty.")
    limit = int(ui["max_upload_mb"]) * 1024 * 1024
    if len(data) > limit:
        raise UploadError(f"The file is {len(data) / 1048576:.1f} MB; the limit is {ui['max_upload_mb']} MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as probe:
                fmt = probe.format
                w, h = probe.size
                if fmt not in ui["allowed_formats"]:
                    raise UploadError(f"The file content is {fmt or 'unknown'}, not an allowed image format.")
                if w * h > ui["max_image_pixels"]:
                    raise UploadError(f"The image has {w * h:,} pixels; the limit is {ui['max_image_pixels']:,}.")
                probe.verify()
            with Image.open(io.BytesIO(data)) as img:
                img.load()
                img = ImageOps.exif_transpose(img)
                rgb = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    except UploadError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise UploadError(f"The file could not be read as an image ({type(exc).__name__}).") from exc
    if rgb.ndim != 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise UploadError("The image has no pixels.")
    return UploadedImage(display, hashlib.sha256(data).hexdigest(), rgb, rgb.shape[1], rgb.shape[0], len(data), fmt)


def draw_faces(rgb: np.ndarray, faces: Sequence[Face], highlight: Optional[int] = None) -> np.ndarray:
    """Copy of the image with numbered boxes (display only, nothing is saved)."""
    import cv2

    out = rgb.copy()
    thick = max(2, int(round(max(out.shape[:2]) / 300)))
    for i, f in enumerate(faces):
        x1, y1, x2, y2 = (int(round(v)) for v in f.box)
        colour = (31, 119, 180) if i != highlight else (214, 39, 40)
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, thick)
        cv2.putText(out, str(i + 1), (max(0, x1), max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * thick / 2, colour, thick)
    return out


# ================================================================ enrollment
@dataclass
class EnrollmentSummary:
    exists: bool
    identities: Dict[str, int] = field(default_factory=dict)
    total_samples: int = 0
    model: str = ""
    error: Optional[str] = None


def enrollment_summary(paths: Optional[DataPaths] = None) -> EnrollmentSummary:
    p = (paths or get_paths()).enrollment
    if not p.is_file():
        return EnrollmentSummary(exists=False)
    try:
        db = load_enrollment(p)
    except EnrollmentError as exc:
        return EnrollmentSummary(exists=True, error=str(exc))
    counts: Dict[str, int] = {}
    for lab in db.labels:
        counts[lab] = counts.get(lab, 0) + 1
    return EnrollmentSummary(True, counts, len(db.labels), db.model)


_LABEL_RE = re.compile(r"^[\w][\w .'-]{0,99}$", re.UNICODE)


def validate_label(label: str) -> str:
    """Identity label rules: 1-100 characters, letters/digits/space/._'- only, no control characters."""
    if not isinstance(label, str):
        raise ValueError("Identity label must be text.")
    clean = label.strip()
    if not clean:
        raise ValueError("Enter an identity label.")
    if not _LABEL_RE.match(clean):
        raise ValueError("The label may contain letters, digits, spaces and . _ ' - only (max 100 characters).")
    return clean


@dataclass
class EnrollmentOutcome:
    ok: bool
    message: str
    label: Optional[str] = None
    samples_for_label: int = 0
    calibration_now_stale: bool = False
    needs_confirmation: List[str] = field(default_factory=list)


def enroll(
    upload: UploadedImage,
    label: str,
    consent: bool,
    confirm_existing_label: bool = False,
    confirm_calibration_reset: bool = False,
    already_submitted: Optional[set] = None,
    paths: Optional[DataPaths] = None,
) -> EnrollmentOutcome:
    """Enroll one face from an uploaded image (Step 3 enroll_person). Never overwrites data.

    Confirmation is required (and nothing is written until given) when the label already
    exists or when enrolling would make an existing calibration stale.
    """
    paths = paths or get_paths()
    if not consent:
        return EnrollmentOutcome(False, "Confirm that this person has given permission to be enrolled.")
    if upload is None:
        return EnrollmentOutcome(False, "Upload an image first.")
    try:
        label = validate_label(label)
    except ValueError as exc:
        return EnrollmentOutcome(False, str(exc))
    key = (upload.sha256, label.casefold())
    if already_submitted is not None and key in already_submitted:
        return EnrollmentOutcome(False, "This image was already enrolled under this label in this session. "
                                        "Nothing was added again.", label)
    summary = enrollment_summary(paths)
    if summary.error:
        return EnrollmentOutcome(False, f"The enrollment file is unreadable and was left untouched: {summary.error}", label)
    needs = []
    existing = next((k for k in summary.identities if k.casefold() == label.casefold()), None)
    if existing is not None and not confirm_existing_label:
        needs.append(f"'{existing}' is already enrolled with {summary.identities[existing]} sample(s). "
                     "Confirm to add another sample for the same person.")
    cal_state = calibration_status(paths).state
    if cal_state in ("READY", "INSUFFICIENT") and not confirm_calibration_reset:
        needs.append("A calibration set exists for the current gallery. Enrolling changes the gallery, so the "
                     "calibration must be rebuilt before conformal p-values can be used again.")
    if needs:
        return EnrollmentOutcome(False, "Confirmation needed before anything is written.", label, needs_confirmation=needs)
    try:
        model, detector = get_models()
    except ModelUnavailable as exc:
        return EnrollmentOutcome(False, str(exc), label)
    result = enroll_person(existing or label, upload.rgb, model=model, detector=detector, enrollment_path=paths.enrollment)
    if not result.ok:
        return EnrollmentOutcome(False, f"Not enrolled: {result.error}", label)
    if already_submitted is not None:
        already_submitted.add(key)
    return EnrollmentOutcome(True, f"Enrolled '{result.label}' ({result.num_embeddings_for_label} sample(s) for this label).",
                             result.label, result.num_embeddings_for_label,
                             calibration_now_stale=cal_state in ("READY", "INSUFFICIENT"))


def detect_preview(upload: UploadedImage) -> Tuple[List[Face], Optional[str]]:
    """Run the Step 2 detector for preview. Returns (faces, error)."""
    try:
        _, detector = get_models()
    except ModelUnavailable as exc:
        return [], str(exc)
    det = detect_faces(upload.rgb, detector=detector)
    return (list(det.faces), None) if det.ok else ([], det.error)


# =============================================================== calibration
@dataclass
class CalibrationStatus:
    """READY, INSUFFICIENT, STALE, NO_ENROLLMENT, INVALID or MISSING, with an explanation."""

    state: str
    message: str
    calibration: Optional[CalibrationSet] = None
    n_samples: int = 0
    n_identities: int = 0
    counts_by_category: Dict[str, int] = field(default_factory=dict)
    required_per_set: int = 0
    category_sufficient: Dict[str, bool] = field(default_factory=dict)
    built_on_enhanced: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return self.state == "READY"


def calibration_status(paths: Optional[DataPaths] = None) -> CalibrationStatus:
    paths = paths or get_paths()
    need = required_samples()
    if not paths.calibration.is_file():
        return CalibrationStatus("MISSING", "No calibration file yet. Build one on the Calibration page from people "
                                            "who are NOT enrolled.", required_per_set=need)
    try:
        cal = load_calibration(paths.calibration)
    except CalibrationError as exc:
        return CalibrationStatus("INVALID", f"The calibration file is invalid and is not used: {exc}", required_per_set=need)
    counts = cal.counts_by_category()
    st = CalibrationStatus(
        "READY", "", cal, len(cal), len(cal.identities), counts, need,
        {c: counts.get(c, 0) >= need for c in QUALITY_CATEGORIES},
        built_on_enhanced="no enhancement" not in str(cal.metadata.get("preprocessing", "")),
        metadata={k: cal.metadata.get(k) for k in ("embedding_model", "num_enrolled_identities", "num_enrolled_samples",
                                                   "preprocessing", "alpha_for_required_samples")},
    )
    try:
        db = load_enrollment(paths.enrollment)
    except EnrollmentError:
        st.state, st.message = "NO_ENROLLMENT", "The enrollment gallery is missing, so the calibration cannot be checked or used."
        return st
    try:
        cal.check_gallery(db)
    except CalibrationError as exc:
        st.state, st.message = "STALE", f"{exc} (enrolling or removing people changes the gallery)."
        return st
    if len(cal) < need:
        st.state = "INSUFFICIENT"
        st.message = (f"Only {len(cal)} calibration sample(s); at least {need} are needed for the pooled set "
                      f"(smallest possible p-value is 1/(n+1)). No p-values are reported until more are added.")
        return st
    st.message = f"{len(cal)} samples from {len(cal.identities)} non-enrolled identities, built for the current gallery."
    return st


IDENTITY_RE = re.compile(config.UI["identity_id_pattern"])


def validate_identity_id(identity: str) -> str:
    if not isinstance(identity, str) or not IDENTITY_RE.match(identity.strip()):
        raise ValueError("Use a pseudonymous ID: letters, digits, _ or -, starting with a letter or digit, max 64 characters.")
    return identity.strip()


def prepare_calibration_samples(
    identity: str,
    uploads: Sequence[UploadedImage],
    existing: Sequence[CalibrationInput] = (),
    paths: Optional[DataPaths] = None,
) -> Tuple[List[CalibrationInput], List[Tuple[str, str]]]:
    """Turn uploaded images of ONE non-enrolled person into calibration inputs (memory only).

    Each image must contain exactly one face. Embeddings stay in memory; only scores are saved later.

    Returns:
        (new inputs, skipped [(display name, reason)]).
    """
    paths = paths or get_paths()
    identity = validate_identity_id(identity)
    summary = enrollment_summary(paths)
    if summary.error or not summary.exists:
        raise ValueError("Enroll the gallery first: calibration is measured against the enrolled identities.")
    if identity.casefold() in {k.casefold() for k in summary.identities}:
        raise ValueError(f"'{identity}' is an enrolled identity. Calibration needs people who are NOT enrolled.")
    model, detector = get_models()
    seen = {c.sample_id for c in existing}
    added, skipped = [], []
    for up in uploads:
        sid = f"{identity}_{up.sha256[:12]}"
        if sid in seen:
            skipped.append((up.name, "the same image was already added"))
            continue
        det = detect_faces(up.rgb, detector=detector)
        if not det.ok or det.num_faces != 1:
            skipped.append((up.name, det.error if not det.ok else f"{det.num_faces} faces found; exactly one is required"))
            continue
        pil = load_image(up.rgb)
        vec = embed_crops(np.stack([crop_face(pil, det.faces[0])]), model=model)[0]
        crop = crop_face_region(pil, det.faces[0])
        q = assess_image_quality(crop, color_order="RGB") if crop is not None else None
        added.append(CalibrationInput(sid, identity, vec, q.category if q is not None and q.ok else None))
        seen.add(sid)
    return added, skipped


def _backup(path: Path, paths: DataPaths) -> Optional[Path]:
    if not path.exists():
        return None
    paths.trash.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    target = paths.trash / f"{stamp}_{path.name}"
    shutil.move(str(path), str(target))
    return target


@dataclass
class CalibrationBuildOutcome:
    ok: bool
    message: str
    n_saved: int = 0
    skipped: List[Tuple[str, str]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    backup: Optional[str] = None
    separation: Dict[str, Any] = field(default_factory=dict)


def _save_built(report, paths: DataPaths, overwrite_confirmed: bool, test_ids: Sequence[str]) -> CalibrationBuildOutcome:
    cal = report.calibration_set
    if len(cal) == 0:
        return CalibrationBuildOutcome(False, "No valid calibration samples, so nothing was saved.", 0, report.skipped, report.warnings)
    if paths.calibration.exists() and not overwrite_confirmed:
        return CalibrationBuildOutcome(False, "A calibration file already exists. Confirm replacing it (the old file is "
                                              "moved to data/trash, not deleted).", 0, report.skipped, report.warnings)
    backup = _backup(paths.calibration, paths)
    save_calibration(cal, paths.calibration)
    sep = separation_report(cal, test_ids, paths)
    return CalibrationBuildOutcome(True, f"Saved {len(cal)} calibration sample(s) from {len(cal.identities)} identities.",
                                   len(cal), report.skipped, report.warnings, str(backup) if backup else None, sep)


def build_calibration_from_uploads(pending: Sequence[CalibrationInput], overwrite_confirmed: bool = False,
                                   test_ids: Sequence[str] = (), paths: Optional[DataPaths] = None) -> CalibrationBuildOutcome:
    paths = paths or get_paths()
    try:
        db = load_enrollment(paths.enrollment)
        report = build_calibration_set(list(pending), db)
    except (EnrollmentError, CalibrationError) as exc:
        return CalibrationBuildOutcome(False, str(exc))
    return _save_built(report, paths, overwrite_confirmed, test_ids)


def build_calibration_from_folder(overwrite_confirmed: bool = False, test_ids: Sequence[str] = (),
                                  paths: Optional[DataPaths] = None) -> CalibrationBuildOutcome:
    """Build from data/calibration/<identity_id>/<images> (fixed folder; no user-supplied paths)."""
    paths = paths or get_paths()
    try:
        db = load_enrollment(paths.enrollment)
        model, detector = get_models()
        report = build_from_directory(paths.calibration_images, db, model=model, detector=detector)
    except (EnrollmentError, CalibrationError, ModelUnavailable) as exc:
        return CalibrationBuildOutcome(False, str(exc))
    return _save_built(report, paths, overwrite_confirmed, test_ids)


def folder_test_identities(paths: Optional[DataPaths] = None) -> List[str]:
    """Identity IDs taken from subfolder names of data/test (if the user organised it that way)."""
    root = (paths or get_paths()).test_images
    return sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []


def parse_identity_list(text: str) -> List[str]:
    return sorted({t.strip() for t in re.split(r"[,\n;]", text or "") if t.strip()})


def separation_report(cal: Optional[CalibrationSet], test_ids: Sequence[str] = (),
                      paths: Optional[DataPaths] = None) -> Dict[str, Any]:
    """Label-based separation checks between enrolled, calibration and test identities.

    Labels cannot reveal the same person stored under two IDs. As a hint only, calibration samples
    whose similarity to the gallery reaches the open-set provisional threshold are counted.
    """
    paths = paths or get_paths()
    summary = enrollment_summary(paths)
    enrolled = {k.casefold() for k in summary.identities}
    tests = sorted(set(test_ids) | set(folder_test_identities(paths)))
    cal_ids = cal.identities if cal is not None else []
    thr = config.OPEN_SET["provisional_threshold"]
    high = [s for s in cal.samples if s.max_similarity >= thr] if cal is not None else []
    return {
        "calibration_identities": len(cal_ids),
        "enrolled_identities": len(enrolled),
        "test_identities_checked": len(tests),
        "calibration_vs_enrolled_overlap": sorted(i for i in cal_ids if i.casefold() in enrolled),
        "calibration_vs_test_overlap": cal.check_disjoint(tests) if cal is not None else [],
        "test_vs_enrolled_overlap": sorted(t for t in tests if t.casefold() in enrolled),
        "high_similarity_calibration_samples": len(high),
        "high_similarity_threshold": thr,
    }


# ================================================================ recognition
@dataclass
class EvidenceSet:
    """Open-set, conformal and decision results for one version (original or enhanced) of a face."""

    version: str
    open_set: OpenSetResult
    conformal: Optional[ConformalResult]
    decision: DecisionResult
    quality: Optional[QualityResult]


@dataclass
class RecognitionReport:
    error: Optional[str] = None
    image_size: Tuple[int, int] = (0, 0)
    faces: List[Face] = field(default_factory=list)
    face_index: Optional[int] = None
    crop: Optional[np.ndarray] = None
    quality: Optional[QualityResult] = None
    enhancement: Optional[EnhancementResult] = None
    original: Optional[EvidenceSet] = None
    enhanced: Optional[EvidenceSet] = None
    calibration_state: str = "MISSING"
    calibration_message: str = ""
    stages: List[StageMeasurement] = field(default_factory=list)
    total_ms: Optional[float] = None
    budget_warnings: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def primary(self) -> Optional[EvidenceSet]:
        """The decision shown first: the original-image evidence (calibration is built on originals)."""
        return self.original


def _embed_crop(crop: np.ndarray, model) -> np.ndarray:
    """FaceNet embedding of an already-cropped face (same preprocessing as Step 3 crop_face)."""
    h, w = crop.shape[:2]
    return embed_crops(np.stack([crop_face(Image.fromarray(crop), Face(box=(0.0, 0.0, float(w), float(h)), confidence=1.0))]),
                       model=model)[0]


def analyze_image(
    upload: UploadedImage,
    face_index: Optional[int] = None,
    enhance: bool = False,
    conformal_mode: str = POOLED,
    log: bool = True,
    paths: Optional[DataPaths] = None,
) -> RecognitionReport:
    """Run Steps 2-8 on one uploaded image, timing each stage (Step 10). Never raises for bad input.

    The original-image evidence always gets a decision. If `enhance` is True, Step 5 runs on the
    crop and the enhanced version is analysed separately; the decision engine is told the evidence
    comes from an enhanced image, so it will not use a p-value calibrated on original images.
    """
    paths = paths or get_paths()
    rep = RecognitionReport(image_size=(upload.width, upload.height))
    try:
        model, detector = get_models()
    except ModelUnavailable as exc:
        rep.error = str(exc)
        return rep

    status = calibration_status(paths)
    rep.calibration_state, rep.calibration_message = status.state, status.message
    try:
        db: Optional[EnrollmentDB] = load_enrollment(paths.enrollment)
    except EnrollmentError as exc:
        db = None
        rep.notes.append(f"No usable enrollment gallery: {exc}")

    policy = ResourcePolicy.from_config()
    mon = ResourceMonitor(policy.track_python_allocations, cpu_reliable_min_ms=policy.cpu_reliable_min_ms)
    dlog = DecisionLogger(paths.decision_log) if log and config.UI["log_decisions"] else None

    def evidence(version: str, vec: np.ndarray, quality: Optional[QualityResult], enhanced: bool, retry: RetryState) -> EvidenceSet:
        cat = quality.category if quality is not None and quality.ok else None
        with mon.stage(f"open_set{'_enhanced' if enhanced else ''}"):
            os_res = (recognize_embedding(vec, enrollment=db, quality_category=cat) if db is not None
                      else recognize_embedding(vec, enrollment_path=paths.enrollment, quality_category=cat))
        conf = None
        with mon.stage(f"conformal{'_enhanced' if enhanced else ''}"):
            if status.usable and db is not None:
                conf = status.calibration.evaluate_embedding(vec, db, conformal_mode, cat)
        with mon.stage(f"decision{'_enhanced' if enhanced else ''}"):
            dec = decide(DecisionInput(open_set=os_res, conformal=conf, quality=quality,
                                       enhancement=rep.enhancement if enhanced else None,
                                       evidence_from_enhanced_image=enhanced,
                                       calibration_built_on_enhanced=status.built_on_enhanced, retry=retry), None, dlog)
        return EvidenceSet(version, os_res, conf, dec, quality)

    try:
        with mon.stage("total"):
            with mon.stage("detection"):
                det = detect_faces(upload.rgb, detector=detector)
            if not det.ok:
                rep.error = det.error
            elif det.num_faces == 0:
                rep.error = "No face was detected. Try a clearer, closer, better-lit photo."
            else:
                rep.faces = list(det.faces)
                idx = int(np.argmax([f.confidence for f in det.faces])) if face_index is None else int(face_index)
                if not 0 <= idx < len(det.faces):
                    rep.error = f"Face number {idx + 1} does not exist; {len(det.faces)} face(s) were found."
                else:
                    rep.face_index = idx
                    face = det.faces[idx]
                    pil = load_image(upload.rgb)
                    with mon.stage("embedding"):
                        vec = embed_crops(np.stack([crop_face(pil, face)]), model=model)[0]
                    with mon.stage("quality"):
                        rep.crop = crop_face_region(pil, face)
                        rep.quality = assess_image_quality(rep.crop, color_order="RGB") if rep.crop is not None else None
                    rep.original = evidence("original", vec, rep.quality, False, RetryState())
                    if enhance and rep.crop is not None:
                        with mon.stage("enhancement"):
                            rep.enhancement = enhance_adaptive(rep.crop, quality=rep.quality, color_order="RGB")
                        if rep.enhancement.ok and rep.enhancement.was_enhanced:
                            with mon.stage("embedding_enhanced"):
                                vec2 = _embed_crop(rep.enhancement.enhanced, model)
                            rep.enhanced = evidence("enhanced", vec2, rep.enhancement.quality_after, True, RetryState(1, 0))
                        elif rep.enhancement.ok:
                            rep.notes.append("No enhancement was recommended for this face crop, so there is no enhanced version.")
                        else:
                            rep.notes.append(f"Enhancement failed: {rep.enhancement.error}")
    except Exception as exc:  # report, never hide
        rep.error = f"Processing failed: {type(exc).__name__}: {exc}"

    rep.stages = list(mon.measurements)
    total = next((m for m in rep.stages if m.name == "total"), None)
    rep.total_ms = total.latency_ms if total else None
    budget = check_budget(policy, frame_ms=rep.total_ms, process_memory_mb=total.process_rss_mb if total else None)
    rep.budget_warnings = budget.warnings
    if log:
        pm = PipelineMeasurement(kind="ui_recognition", device=device_info(), stages=rep.stages, total_ms=rep.total_ms,
                                 budget=budget, models=model_status()["load_records"], input_kind="uploaded image")
        ResourceLogger(paths.resource_log).log(pm)
    return rep


# ======================================================== sequence (Step 9)
def analyze_sequence(uploads: Sequence[UploadedImage], conformal_mode: str = POOLED, log: bool = True,
                     paths: Optional[DataPaths] = None):
    """Run a Step 9 session over uploaded frames in order, with Step 10 monitoring.

    Needs a READY calibration (otherwise no frame could ever reach a terminal decision).

    Returns:
        (manager, session PipelineMeasurement, per-frame measurements, error or None).
    """
    from modules.resource_monitor import MonitoredPipeline, run_monitored_session
    from modules.sequential_evidence import SequentialEvidenceManager

    paths = paths or get_paths()
    status = calibration_status(paths)
    if not status.usable:
        return None, None, [], f"Sequence mode needs a ready calibration set. Current state: {status.state}. {status.message}"
    try:
        db = load_enrollment(paths.enrollment)
        get_models()
    except (EnrollmentError, ModelUnavailable) as exc:
        return None, None, [], str(exc)
    dlog = DecisionLogger(paths.decision_log) if log and config.UI["log_decisions"] else None
    mgr = SequentialEvidenceManager(sequential_logger=SequentialLogger(paths.sequential_log) if log else None,
                                    decision_logger=dlog)
    pipe = MonitoredPipeline(status.calibration, db, cache=get_cache(),
                             resource_logger=ResourceLogger(paths.resource_log) if log else None,
                             conformal_mode=conformal_mode)
    mgr, session, frames = run_monitored_session([u.rgb for u in uploads], pipe, manager=mgr)
    return mgr, session, frames, None


# ================================================================== history
def read_history(paths: Optional[DataPaths] = None) -> Dict[str, List[Dict[str, Any]]]:
    """Locally logged summaries (newest first). These logs never contain images or embeddings."""
    paths = paths or get_paths()
    decisions = DecisionLogger(paths.decision_log).read_all()
    keep = ("timestamp", "action", "evidence_status", "reason_code", "similarity", "p_value", "n_calibration",
            "quality_category", "enhancement_retries_used", "frame_retries_used", "policy_version")
    decisions = [{k: r.get(k) for k in keep} for r in decisions]
    sessions = [{k: r.get(k) for k in ("timestamp", "frames_processed", "usable_records", "stop_reason", "final_action",
                                       "final_evidence_status", "candidate_consistency", "policy_version")}
                for r in SequentialLogger(paths.sequential_log).read_all()]
    resources = [{"timestamp": r.get("timestamp"), "kind": r.get("kind"), "input_kind": r.get("input_kind"),
                  "device": r.get("device"), "total_pipeline_ms": r.get("total_pipeline_ms"),
                  "process_rss_mb": r.get("process_rss_mb"), "energy_status": r.get("energy_status"),
                  "within_budget": r.get("within_budget")}
                 for r in ResourceLogger(paths.resource_log).read_all()]
    return {k: list(reversed(v)) for k, v in (("decisions", decisions), ("sessions", sessions), ("resources", resources))}


# ============================================================ local data ops
def local_data_inventory(paths: Optional[DataPaths] = None) -> List[Dict[str, Any]]:
    paths = paths or get_paths()
    items = [("Enrollment gallery", paths.enrollment), ("Calibration scores", paths.calibration),
             ("Decision log", paths.decision_log), ("Sequential session log", paths.sequential_log),
             ("Resource log", paths.resource_log)]
    out = []
    for label, p in items:
        out.append({"item": label, "location": str(p), "exists": p.is_file(),
                    "size_kb": round(p.stat().st_size / 1024, 1) if p.is_file() else None})
    return out


DELETABLE = {"enrollment", "calibration", "decision_log", "sequential_log", "resource_log"}


def move_to_trash(item: str, confirm_text: str, paths: Optional[DataPaths] = None) -> Path:
    """Move a local data file to data/trash/ (reversible). Requires the typed confirmation word.

    Raises:
        ConfirmationRequired: wrong or missing confirmation.
        ValueError: unknown item. FileNotFoundError: nothing to move.
    """
    paths = paths or get_paths()
    if item not in DELETABLE:
        raise ValueError(f"Unknown item '{item}'.")
    if confirm_text != config.UI["confirm_word"]:
        raise ConfirmationRequired(f"Type {config.UI['confirm_word']} to confirm.")
    target = getattr(paths, item)
    if not target.is_file():
        raise FileNotFoundError(f"There is no {item.replace('_', ' ')} file to remove.")
    return _backup(target, paths)


def energy_status() -> Dict[str, Any]:
    return {"status": ENERGY_UNAVAILABLE, "note": ENERGY_NOTE}


# ============================================================ AI restoration
@dataclass
class RestorationComparison:
    """Restoration result plus recognition on the original and the restored image.

    The decision for the ORIGINAL image is the only one that can grant an identity. The restored
    image is analysed as evidence from a processed image (like an enhanced one): the decision engine
    then refuses to use a p-value calibrated on original images, so ACCEPT is not reachable from it.
    """

    restoration: Any = None                     # modules.face_restoration.RestorationResult
    original: Optional[EvidenceSet] = None
    restored: Optional[EvidenceSet] = None
    original_report: Optional[RecognitionReport] = None
    embedding_similarity: Optional[float] = None  # cosine(original face, restored face)
    notes: List[str] = field(default_factory=list)
    error: Optional[str] = None


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def restoration_comparison(upload: UploadedImage, face_index: Optional[int] = None, conformal_mode: str = POOLED,
                           paths: Optional[DataPaths] = None) -> RestorationComparison:
    """Restore one uploaded face and compare recognition before and after. Never raises for bad input.

    Nothing is written to disk and no decision is logged. The original upload is not modified.
    """
    from modules import face_restoration as FR
    from modules.face_recognition import cosine_similarity

    paths = paths or get_paths()
    out = RestorationComparison()
    try:
        model, detector = get_models()
    except ModelUnavailable as exc:
        out.error = str(exc)
        return out

    before_hash = hashlib.sha256(upload.rgb.tobytes()).hexdigest()
    out.restoration = rr = FR.restore_face_image(upload.rgb, face_index=face_index, detector=detector)
    if hashlib.sha256(upload.rgb.tobytes()).hexdigest() != before_hash:  # defensive; must never happen
        out.error = "Internal error: the original image was modified."
        return out
    if not rr.ok:
        out.error = rr.error
        return out

    # ---- original image: the normal, fully calibrated pipeline
    out.original_report = orig_rep = analyze_image(upload, face_index=rr.face_index, enhance=False,
                                                   conformal_mode=conformal_mode, log=False, paths=paths)
    out.original = orig_rep.original
    if orig_rep.error:
        out.notes.append(f"Recognition on the original image failed: {orig_rep.error}")

    # ---- restored image: advisory evidence only
    status = calibration_status(paths)
    try:
        db: Optional[EnrollmentDB] = load_enrollment(paths.enrollment)
    except EnrollmentError as exc:
        db = None
        out.notes.append(f"No usable enrollment gallery: {exc}")
    try:
        det = detect_faces(rr.restored, detector=detector)
        if not det.ok or det.num_faces == 0:
            out.notes.append("No face was detected in the restored image, so it cannot be compared for recognition.")
            return out
        scale = rr.upscale_factor
        ref_box = tuple(v * scale for v in orig_rep.faces[rr.face_index].box) if orig_rep.faces and orig_rep.face_index is not None else None
        if ref_box is None:
            idx = int(np.argmax([f.confidence for f in det.faces]))
        else:
            ious = [_iou(f.box, ref_box) for f in det.faces]
            idx = int(np.argmax(ious))
            if ious[idx] < 0.3:
                out.notes.append("The face found in the restored image does not overlap the original face, "
                                 "so recognition results are not compared.")
                return out
        face = det.faces[idx]
        pil = load_image(rr.restored)
        vec = embed_crops(np.stack([crop_face(pil, face)]), model=model)[0]
        crop = crop_face_region(pil, face)
        quality = assess_image_quality(crop, color_order="RGB") if crop is not None else None
        cat = quality.category if quality is not None and quality.ok else None
        os_res = (recognize_embedding(vec, enrollment=db, quality_category=cat) if db is not None
                  else recognize_embedding(vec, enrollment_path=paths.enrollment, quality_category=cat))
        conf = status.calibration.evaluate_embedding(vec, db, conformal_mode, cat) if status.usable and db is not None else None
        dec = decide(DecisionInput(open_set=os_res, conformal=conf, quality=quality, evidence_from_enhanced_image=True,
                                   calibration_built_on_enhanced=status.built_on_enhanced,
                                   retry=RetryState(1, 0)), None, None)
        out.restored = EvidenceSet("restored", os_res, conf, dec, quality)
        # how far the restored face moved away from the original in FaceNet space
        if rr.original_face is not None:
            vec0 = _embed_crop(rr.original_face, model)
            out.embedding_similarity = float(cosine_similarity(vec0, vec))
    except Exception as exc:  # report, never hide
        out.notes.append(f"Recognition on the restored image failed: {type(exc).__name__}: {exc}")
        return out

    if out.original is not None and out.restored is not None:
        o, r = out.original.open_set, out.restored.open_set
        if r.best_score is not None and o.best_score is not None and r.best_score > o.best_score:
            out.notes.append("The restored face scores higher similarity than the original. This is NOT evidence "
                             "of a better match: the model may have generated detail that resembles the gallery.")
        if r.best_candidate != o.best_candidate:
            out.notes.append("The restored image points to a different best candidate than the original. "
                             "Treat the result as unreliable.")
    return out
