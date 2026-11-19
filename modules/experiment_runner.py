"""Experimental evaluation framework (Step 12).

This runner produces results ONLY from a real, documented, consented dataset that the user
supplies. It never generates, downloads or simulates face data. Without a dataset it writes a
clearly labelled "pending" status and no metrics or charts.

Dataset layout
    <dataset_root>/
        dataset_card.json            required: name, source, licence, consent_confirmed (true), consent_statement
        <identity_id>/<images>       one folder per person; folder names should be pseudonymous IDs

Identity groups (strictly disjoint; checked before any model is run, and again afterwards)
    GALLERY       enrolled identities. `enroll_images_per_identity` images are enrolled; their other
                  images are GENUINE PROBES (different images, same identity: this is unavoidable when
                  measuring true accepts, and those images are never enrolled).
    CALIBRATION   never enrolled, never tested. `calibration_images_per_identity` images give the
                  conformal calibration scores.
    TEST_UNKNOWN  never enrolled, never calibrated, never used for any tuning. Their images are the
                  UNKNOWN PROBES.
    No threshold is tuned in this runner: every threshold comes from config.py, fixed before the run.
    The config is fingerprinted before and after the run to prove it was not changed.

Exclusions (label-free quality control on ORIGINAL images, applied identically to every group
before the split): unreadable files, unsupported files, images whose original has no face or more
than one face, identities left with no usable image, and duplicate images (same SHA-256). Every
exclusion is recorded with its reason. Under degradation, detection failures are NOT exclusions:
they are counted as failures to acquire.

Methods (all see the same probes under the same conditions)
    B1_fixed_threshold      nearest enrolled identity; ACCEPT if cosine >= fixed threshold, else REJECT
    B2_open_set             Step 6 open-set outcome; ACCEPT only for KNOWN_CANDIDATE with the decision
                            policy's runner-up margin, REJECT otherwise (no conformal p-value)
    B3_quality_aware        B2 + ACCEPT only when image quality is in the policy's accept categories
    A_quality_conformal     B3 + ACCEPT only when the conformal p-value <= alpha (binary, no gating)
    P_single                uncertainty-gated decision engine (conformal + quality), one frame, no enhancement
    P_single_enh            P_single + adaptive enhancement retry (judged against an ENHANCED calibration set)
    P_multi                 P_single over a sequence of frames (Step 9), no enhancement
    PROPOSED                P_multi + adaptive enhancement retry (all components)
    Single-frame methods give one decision per probe image. Multi-frame methods give one decision per
    sequence (consecutive probe images of one identity under one condition). Frames and enhancement
    calls used per decision are reported as the computational budget.

    Multi-frame "sequences" are built from separate still images of a person, not from video. Real
    video frames are more strongly correlated, so these results may not carry over to video.

Statistics: rates are reported with k, n, Wilson 95 % intervals (independent-trial assumption) and
identity-level cluster-bootstrap intervals for headline numbers. Ablation differences use a paired
identity-level bootstrap. Conformal p-values are checked empirically on held-out unknown identities;
that is a check, not a guarantee, and it is not a biometric FAR guarantee.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import math
import platform
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

import config
from modules import evaluation_metrics as EM
from modules.conformal_calibration import (
    POOLED,
    QUALITY,
    QUALITY_CATEGORIES,
    CalibrationInput,
    CalibrationSet,
    build_calibration_set,
    nonconformity_from_similarity,
    required_samples,
)
from modules.decision_engine import (
    ACCEPT,
    CAPTURE_ANOTHER_FRAME,
    ENHANCE_AND_RETRY,
    REJECT,
    DecisionInput,
    DecisionPolicy,
    RetryState,
    decide,
)
from modules.degradations import DEFAULT_CONDITIONS, Condition, degrade, degradation_record
from modules.face_detection import Face, detect_faces, load_image
from modules.face_recognition import EMBEDDING_DIM, EnrollmentDB, compare_to_enrolled, crop_face, embed_crops
from modules.image_enhancement import enhance_adaptive
from modules.image_quality import QualityResult, assess_image_quality, crop_face_region
from modules.open_set_recognition import KNOWN_CANDIDATE, recognize_embedding
from modules.resource_monitor import ModelCache, ResourceMonitor, device_info
from modules.sequential_evidence import FrameInput, SequentialEvidenceManager

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
GALLERY, CALIBRATION, TEST_UNKNOWN = "gallery", "calibration", "test_unknown"
METHODS = ("B1_fixed_threshold", "B2_open_set", "B3_quality_aware", "A_quality_conformal",
           "P_single", "P_single_enh", "P_multi", "PROPOSED")
SINGLE_METHODS = METHODS[:6]
MULTI_METHODS = ("P_multi", "PROPOSED")
METHOD_DESCRIPTIONS = {
    "B1_fixed_threshold": "Baseline 1: FaceNet nearest identity with a fixed cosine threshold",
    "B2_open_set": "Baseline 2: open-set recognition without conformal calibration",
    "B3_quality_aware": "Baseline 3: quality-aware open-set recognition without the gated decision engine",
    "A_quality_conformal": "Ablation: B3 + conformal p-value, binary decision (no gating)",
    "P_single": "Gated decision engine + conformal, single frame, no enhancement",
    "P_single_enh": "Gated decision engine + conformal + adaptive enhancement, single frame",
    "P_multi": "Gated decision engine + conformal + sequential evidence, no enhancement",
    "PROPOSED": "Proposed: open-set + conformal + gated decisions + enhancement + sequential evidence",
}
ABLATIONS = [  # (component, without, with, unit)
    ("adaptive enhancement", "P_single", "P_single_enh", "image"),
    ("conformal calibration", "B3_quality_aware", "A_quality_conformal", "image"),
    ("uncertainty-gated decisions", "A_quality_conformal", "P_single", "image"),
    ("multi-frame evidence", "P_single_first_frame", "P_multi", "sequence"),
    ("all proposed components vs Baseline 1", "B1_fixed_threshold", "P_single_enh", "image"),
]


class DatasetError(ValueError):
    """The dataset is missing, undocumented, unconsented or unusable."""


class LeakageError(RuntimeError):
    """Identity or image overlap between groups was detected."""


# ================================================================ dataset
@dataclass
class ImageRef:
    identity: str
    relpath: str
    sha256: str

    @property
    def image_id(self) -> str:
        return self.sha256[:16]


@dataclass
class DatasetCard:
    name: str
    source: str
    license: str
    consent_confirmed: bool
    consent_statement: str
    notes: str = ""

    @classmethod
    def load(cls, root: Path) -> "DatasetCard":
        if not Path(root).is_dir():
            raise DatasetError(f"Dataset folder not found: {root}")
        path = Path(root) / "dataset_card.json"
        if not path.is_file():
            raise DatasetError(f"{path} is missing. Every dataset needs a card stating its source, licence and consent.")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DatasetError(f"dataset_card.json is unreadable: {exc}") from exc
        missing = [k for k in ("name", "source", "license", "consent_confirmed", "consent_statement") if k not in raw]
        if missing:
            raise DatasetError(f"dataset_card.json lacks: {', '.join(missing)}.")
        if raw["consent_confirmed"] is not True:
            raise DatasetError("dataset_card.json must state consent_confirmed: true. The runner will not use "
                               "face images without documented permission.")
        for k in ("name", "source", "license", "consent_statement"):
            if not isinstance(raw[k], str) or not raw[k].strip():
                raise DatasetError(f"dataset_card.json field '{k}' must be a non-empty string.")
        return cls(raw["name"], raw["source"], raw["license"], True, raw["consent_statement"], str(raw.get("notes", "")))


def load_image_file(path: Path) -> Tuple[np.ndarray, str]:
    """Read an image file into an RGB uint8 array (EXIF orientation applied) and its SHA-256."""
    data = Path(path).read_bytes()
    if not data:
        raise ValueError("empty file")
    with Image.open(io.BytesIO(data)) as img:
        img.load()
        rgb = np.asarray(ImageOps.exif_transpose(img).convert("RGB"), dtype=np.uint8).copy()
    return rgb, hashlib.sha256(data).hexdigest()


def scan_dataset(root: Path) -> Tuple[Dict[str, List[Path]], List[Dict[str, str]]]:
    """List image files per identity folder. Returns (identities, exclusions)."""
    root = Path(root)
    if not root.is_dir():
        raise DatasetError(f"Dataset folder not found: {root}")
    ids: Dict[str, List[Path]] = {}
    excl: List[Dict[str, str]] = []
    import re

    pattern = re.compile(config.UI["identity_id_pattern"])
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if not pattern.match(d.name):
            excl.append({"identity": d.name, "item": d.name, "reason": "identity folder name is not a valid pseudonymous ID"})
            continue
        files = []
        for f in sorted(d.iterdir()):
            if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES:
                files.append(f)
            elif f.is_file():
                excl.append({"identity": d.name, "item": f.name, "reason": "unsupported file type"})
        if files:
            ids[d.name] = files
        else:
            excl.append({"identity": d.name, "item": d.name, "reason": "no image files"})
    return ids, excl


@dataclass
class Split:
    gallery: List[str]
    calibration: List[str]
    test_unknown: List[str]
    enroll: Dict[str, List[ImageRef]]
    genuine_probes: Dict[str, List[ImageRef]]
    calibration_images: Dict[str, List[ImageRef]]
    unknown_probes: Dict[str, List[ImageRef]]
    unused: Dict[str, List[ImageRef]] = field(default_factory=dict)

    def groups(self) -> Dict[str, List[str]]:
        return {GALLERY: self.gallery, CALIBRATION: self.calibration, TEST_UNKNOWN: self.test_unknown}

    def summary(self) -> Dict[str, Any]:
        def n(d):
            return sum(len(v) for v in d.values())

        return {
            "identities": {GALLERY: len(self.gallery), CALIBRATION: len(self.calibration), TEST_UNKNOWN: len(self.test_unknown)},
            "images": {"enrollment": n(self.enroll), "genuine_probes": n(self.genuine_probes),
                       "calibration": n(self.calibration_images), "unknown_probes": n(self.unknown_probes),
                       "unused_calibration_images": n(self.unused)},
            "identity_ids": self.groups(),
        }


def make_split(images: Dict[str, List[ImageRef]], exp: Dict[str, Any],
               explicit: Optional[Dict[str, List[str]]] = None) -> Split:
    """Seeded identity-level split. `explicit` (from split.json) overrides the random assignment."""
    rng = np.random.default_rng(int(exp["seed"]))
    k_enroll = int(exp["enroll_images_per_identity"])
    cap = exp.get("max_probe_images_per_identity")

    def shuffled(seq):
        seq = sorted(seq)
        return [seq[i] for i in rng.permutation(len(seq))]

    if explicit is not None:
        g, c, t = (list(explicit.get(k, [])) for k in (GALLERY, CALIBRATION, TEST_UNKNOWN))
        unknown_ids = set(g + c + t) - set(images)
        if unknown_ids:
            raise DatasetError(f"split.json names identities that are not in the dataset: {sorted(unknown_ids)}")
    else:
        ids = shuffled(images)
        if exp.get("max_identities"):
            ids = ids[: int(exp["max_identities"])]
        eligible = [i for i in ids if len(images[i]) >= k_enroll + 1]
        n = len(ids)
        n_g = max(1, int(round(exp["gallery_identity_fraction"] * n)))
        g = eligible[:n_g]
        rest = [i for i in ids if i not in set(g)]
        n_c = max(1, int(round(exp["calibration_identity_fraction"] * n)))
        c, t = rest[:n_c], rest[n_c:]
    if len(g) < 1 or len(c) < 1 or len(t) < 1:
        raise DatasetError(f"Not enough identities for three disjoint groups (gallery {len(g)}, calibration {len(c)}, "
                           f"test {len(t)}). Gallery identities need at least {k_enroll + 1} usable images.")
    enroll, probes, cal, unk, unused = {}, {}, {}, {}, {}
    for i in g:
        imgs = shuffled_refs(images[i], rng)
        if len(imgs) < k_enroll + 1:
            raise DatasetError(f"Gallery identity {i} has {len(imgs)} usable image(s); {k_enroll + 1} are needed.")
        enroll[i], probes[i] = imgs[:k_enroll], imgs[k_enroll:][: cap or None]
    m = exp.get("calibration_images_per_identity")
    for i in c:
        imgs = shuffled_refs(images[i], rng)
        cal[i], unused[i] = (imgs[:m], imgs[m:]) if m else (imgs, [])
    for i in t:
        unk[i] = shuffled_refs(images[i], rng)[: cap or None]
    return Split(g, c, t, enroll, probes, cal, unk, unused)


def shuffled_refs(refs: Sequence[ImageRef], rng: np.random.Generator) -> List[ImageRef]:
    refs = sorted(refs, key=lambda r: r.relpath)
    return [refs[i] for i in rng.permutation(len(refs))]


def leakage_report(split: Split) -> Dict[str, Any]:
    """Check identity and image separation. Raises LeakageError on any overlap."""
    norm = {k: {x.casefold() for x in v} for k, v in split.groups().items()}
    problems = []
    for a, b in ((GALLERY, CALIBRATION), (GALLERY, TEST_UNKNOWN), (CALIBRATION, TEST_UNKNOWN)):
        both = sorted(norm[a] & norm[b])
        if both:
            problems.append(f"identities in both {a} and {b}: {both}")
    roles = {"enrollment": split.enroll, "genuine_probes": split.genuine_probes,
             "calibration": split.calibration_images, "unknown_probes": split.unknown_probes}
    seen: Dict[str, str] = {}
    for role, d in roles.items():
        for refs in d.values():
            for r in refs:
                if r.sha256 in seen and seen[r.sha256] != role:
                    problems.append(f"the same image ({r.image_id}) is used for {seen[r.sha256]} and {role}")
                seen.setdefault(r.sha256, role)
    report = {"identity_groups_disjoint": not any("identities in both" in p for p in problems),
              "images_disjoint_across_roles": not any("same image" in p for p in problems),
              "enrollment_vs_probe_images_disjoint": all(
                  not ({r.sha256 for r in split.enroll[i]} & {r.sha256 for r in split.genuine_probes[i]}) for i in split.gallery),
              "thresholds_tuned_on_test_data": False,
              "problems": problems}
    if problems:
        raise LeakageError("; ".join(problems))
    return report


def config_fingerprint() -> str:
    """Hash of every setting that influences decisions; compared before and after a run."""
    blob = json.dumps({k: getattr(config, k) for k in ("DETECTION", "RECOGNITION", "OPEN_SET", "QUALITY", "ENHANCEMENT",
                                                         "CONFORMAL", "DECISION_POLICY", "SEQUENTIAL")},
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ============================================================ features
@dataclass
class Feature:
    """Everything measured for one image under one condition (no pixels kept except the face crop)."""

    ref: ImageRef
    role: str
    condition: str
    ok: bool
    error: Optional[str] = None
    vec: Optional[np.ndarray] = None
    crop: Optional[np.ndarray] = None
    quality: Optional[QualityResult] = None
    timings: Dict[str, float] = field(default_factory=dict)
    enh_vec: Optional[np.ndarray] = None
    enh_quality: Optional[QualityResult] = None
    enh_applied: Optional[List[str]] = None
    degradation: Dict[str, Any] = field(default_factory=dict)

    @property
    def category(self) -> Optional[str]:
        return self.quality.category if self.quality is not None and self.quality.ok else None


class FeatureExtractor:
    """Detection, embedding, quality and (on demand) enhancement, with per-stage timing."""

    def __init__(self, cache: ModelCache, seed: int, monitor: Optional[ResourceMonitor] = None):
        self.cache, self.seed = cache, seed
        self.monitor = monitor or ResourceMonitor()
        self.stage_log: List[Dict[str, Any]] = []

    def _timed(self, name: str, fn: Callable[[], Any], tag: Dict[str, Any]) -> Tuple[Any, float]:
        with self.monitor.stage(name) as m:
            out = fn()
        self.stage_log.append({"stage": name, "latency_ms": m.latency_ms, "process_cpu_percent": m.process_cpu_percent,
                               "cpu_reliable": m.cpu_reliable, "process_rss_mb": m.process_rss_mb, **tag})
        return out, m.latency_ms or 0.0

    def extract(self, ref: ImageRef, rgb: np.ndarray, role: str, cond: Condition) -> Feature:
        tag = {"role": role, "condition": cond.name}
        img = degrade(rgb, cond, self.seed, ref.sha256)
        f = Feature(ref, role, cond.name, ok=False, degradation=degradation_record(rgb, img, cond))
        det, f.timings["detection"] = self._timed("detection", lambda: detect_faces(img, detector=self.cache.detector), tag)
        if not det.ok:
            f.error = det.error
            return f
        if det.num_faces == 0:
            f.error = "no face detected"
            return f
        face = max(det.faces, key=lambda x: x.confidence)
        if det.num_faces > 1:
            f.degradation["faces_detected"] = det.num_faces
        pil = load_image(img)
        f.vec, f.timings["embedding"] = self._timed(
            "embedding", lambda: embed_crops(np.stack([crop_face(pil, face)]), model=self.cache.model)[0], tag)

        def q():
            c = crop_face_region(pil, face)
            return c, (assess_image_quality(c, color_order="RGB") if c is not None else None)

        (f.crop, f.quality), f.timings["quality"] = self._timed("quality", q, tag)
        f.ok = f.crop is not None
        if not f.ok:
            f.error = "face box outside the image"
        return f

    def enhance(self, f: Feature) -> Feature:
        """Adaptive enhancement of the face crop and its embedding (computed once, cached on f)."""
        if f.enh_vec is not None or not f.ok:
            return f
        tag = {"role": f.role, "condition": f.condition}
        res, f.timings["enhancement"] = self._timed("enhancement", lambda: enhance_adaptive(f.crop, quality=f.quality), tag)
        crop = res.enhanced if res.ok else f.crop
        f.enh_applied = res.methods_applied if res.ok else []
        h, w = crop.shape[:2]
        face = Face(box=(0.0, 0.0, float(w), float(h)), confidence=1.0)
        f.enh_vec, f.timings["embedding_enhanced"] = self._timed(
            "embedding_enhanced", lambda: embed_crops(np.stack([crop_face(Image.fromarray(crop), face)]), model=self.cache.model)[0], tag)
        f.enh_quality = (res.quality_after if res.ok and res.quality_after is not None
                         else assess_image_quality(crop, color_order="RGB"))
        return f


# ======================================================= method evaluation
@dataclass
class World:
    db: EnrollmentDB
    cal: CalibrationSet
    cal_enh: CalibrationSet
    policy: DecisionPolicy
    fixed_threshold: float
    mode: str
    extractor: FeatureExtractor


def _record(f: Feature, method: str, is_genuine: bool, action: str, predicted: Optional[str] = None,
            similarity=None, p_value=None, fail_closed=False, frames=1, enh_calls=0, decision_ms=0.0,
            evidence_status=None, quality_category=None, unit_id=None, compute_ms=None) -> Dict[str, Any]:
    return {"method": method, "condition": f.condition, "unit_id": unit_id or f.ref.image_id, "identity": f.ref.identity,
            "is_genuine": is_genuine, "true_label": f.ref.identity if is_genuine else None, "action": action,
            "predicted": predicted, "similarity": similarity, "p_value": p_value, "fail_closed": fail_closed,
            "no_face": not f.ok, "quality_category": quality_category if quality_category is not None else f.category,
            "frames_used": frames, "enhancement_calls": enh_calls, "decision_ms": decision_ms,
            "evidence_status": evidence_status,
            "compute_ms": compute_ms if compute_ms is not None else sum(f.timings.values()) + decision_ms}


def _conformal(w: World, cal: CalibrationSet, vec, category):
    return cal.evaluate_embedding(vec, w.db, w.mode, category)


def evaluate_single(w: World, f: Feature, is_genuine: bool) -> List[Dict[str, Any]]:
    """All single-frame methods on one probe feature."""
    if not f.ok:
        return [_record(f, m, is_genuine, "NO_FACE") for m in SINGLE_METHODS]
    out = []
    t0 = time.perf_counter()
    comp = compare_to_enrolled(f.vec, w.db, threshold=None)
    sim, best = comp.best_score, comp.best_label
    b1 = ACCEPT if sim >= w.fixed_threshold else REJECT
    out.append(_record(f, "B1_fixed_threshold", is_genuine, b1, best if b1 == ACCEPT else None, sim,
                       decision_ms=(time.perf_counter() - t0) * 1000))

    t0 = time.perf_counter()
    os_res = recognize_embedding(f.vec, enrollment=w.db, quality_category=f.category)
    cands = os_res.candidates
    margin_ok = len(cands) < 2 or (cands[0].score - cands[1].score) >= w.policy.accept_min_margin
    b2 = ACCEPT if os_res.outcome == KNOWN_CANDIDATE and margin_ok else REJECT
    t_b2 = (time.perf_counter() - t0) * 1000
    out.append(_record(f, "B2_open_set", is_genuine, b2, os_res.best_candidate if b2 == ACCEPT else None, sim, decision_ms=t_b2))
    b3 = ACCEPT if b2 == ACCEPT and f.category in w.policy.accept_quality_categories else REJECT
    out.append(_record(f, "B3_quality_aware", is_genuine, b3, os_res.best_candidate if b3 == ACCEPT else None, sim, decision_ms=t_b2))

    t0 = time.perf_counter()
    conf = _conformal(w, w.cal, f.vec, f.category)
    p = conf.p_value if conf.ok else None
    t_cf = (time.perf_counter() - t0) * 1000
    a = ACCEPT if b3 == ACCEPT and p is not None and p <= w.policy.conformal_alpha else REJECT
    out.append(_record(f, "A_quality_conformal", is_genuine, a, os_res.best_candidate if a == ACCEPT else None, sim, p,
                       decision_ms=t_b2 + t_cf))

    for method, enh in (("P_single", False), ("P_single_enh", True)):
        t0 = time.perf_counter()
        d = decide(DecisionInput(open_set=os_res, conformal=conf, quality=f.quality,
                                 enhanced_calibration_available=True if enh else None), w.policy)
        enh_calls = 0
        if enh and d.action == ENHANCE_AND_RETRY:
            w.extractor.enhance(f)
            enh_calls = 1
            os2 = recognize_embedding(f.enh_vec, enrollment=w.db, quality_category=f.enh_quality.category)
            cf2 = _conformal(w, w.cal_enh, f.enh_vec, f.enh_quality.category)
            d = decide(DecisionInput(open_set=os2, conformal=cf2, quality=f.enh_quality, evidence_from_enhanced_image=True,
                                     calibration_built_on_enhanced=True, enhanced_calibration_available=True,
                                     retry=RetryState(1, 0)), w.policy)
        ms = (time.perf_counter() - t0) * 1000 + t_b2 + t_cf
        out.append(_record(f, method, is_genuine, d.action, d.candidate if d.action == ACCEPT else None, d.similarity,
                           d.p_value, fail_closed=d.action == REJECT and not d.rejected_for_unknown_person_evidence,
                           enh_calls=enh_calls, decision_ms=ms, evidence_status=d.evidence_status))
    return out


def _frame_input(w: World, f: Feature, enh_available: bool, enhanced: bool = False) -> FrameInput:
    if not f.ok:
        return FrameInput(error=f.error or "no face", source_id=f.ref.image_id)
    vec, q, cal = (f.enh_vec, f.enh_quality, w.cal_enh) if enhanced else (f.vec, f.quality, w.cal)
    cat = q.category if q is not None and q.ok else None
    return FrameInput(open_set=recognize_embedding(vec, enrollment=w.db, quality_category=cat),
                      conformal=_conformal(w, cal, vec, cat), quality=q,
                      evidence_from_enhanced_image=enhanced, calibration_built_on_enhanced=enhanced,
                      is_enhancement_retry=enhanced, source_id=f.ref.image_id + ("_enh" if enhanced else ""),
                      enhanced_calibration_available=True if enh_available else None)


def evaluate_sequence(w: World, frames: List[Feature], is_genuine: bool, unit_id: str) -> List[Dict[str, Any]]:
    """P_multi and PROPOSED on one sequence, plus P_single on its first frame (for the paired ablation)."""
    out = []
    first = evaluate_single(w, frames[0], is_genuine)
    for r in first:
        if r["method"] == "P_single":
            out.append({**r, "method": "P_single_first_frame", "unit_id": unit_id})
    for method, enh in (("P_multi", False), ("PROPOSED", True)):
        mgr = SequentialEvidenceManager(policy=w.policy)
        by_id = {f.ref.image_id: f for f in frames}
        used: List[Feature] = []
        calls = {"n": 0}

        def retry_cb(record, enh=enh):
            f = by_id[record.raw.source_id] if record.raw is not None and record.raw.source_id in by_id else used[-1]
            w.extractor.enhance(f)
            calls["n"] += 1
            return _frame_input(w, f, enh, enhanced=True)

        t0 = time.perf_counter()
        for f in frames:
            used.append(f)
            outcome = mgr.add_frame(_frame_input(w, f, enh))
            guard = 0  # the engine allows one enhancement per frame; the guard only prevents a runaway loop
            while enh and not outcome.finished and outcome.next_action == ENHANCE_AND_RETRY and guard < 3:
                outcome = mgr.add_frame(retry_cb(mgr.history[-1]))
                guard += 1
            if outcome.finished:
                break
        if not mgr.finished:
            mgr.run([])
        d = mgr.last_decision
        ms = (time.perf_counter() - t0) * 1000
        compute = sum(sum(f.timings.values()) for f in used) + ms
        rec = _record(frames[0], method, is_genuine, d.action if d else CAPTURE_ANOTHER_FRAME,
                      d.candidate if d is not None and d.action == ACCEPT else None,
                      d.similarity if d else None, d.p_value if d else None,
                      fail_closed=bool(d and d.action == REJECT and not d.rejected_for_unknown_person_evidence),
                      frames=mgr.frames_processed, enh_calls=calls["n"], decision_ms=ms,
                      evidence_status=d.evidence_status if d else None, unit_id=unit_id, compute_ms=compute)
        rec["no_face"] = all(not f.ok for f in used)
        rec["stop_reason"] = mgr.stop_reason
        rec["frame_actions"] = [r.frame_decision_action for r in mgr.history]
        out.append(rec)
    return out


# ================================================================ metrics
def _metrics_rows(records: List[Dict[str, Any]], method: str, condition: str, unit: str, n_boot: int, seed: int,
                  quality_category: str = "all") -> List[Dict[str, Any]]:
    rows = []
    counts = EM.count_outcomes(records)
    rm = EM.recognition_metrics(counts)
    boot = {}
    if n_boot and records:
        for name, fn in (("TAR", _tar), ("FAR", _far)):
            lo, hi, nb = EM.cluster_bootstrap_ci(records, lambda r: r["identity"], fn, n_boot, seed)
            boot[name] = (lo, hi, nb)
    for name, v in {**rm, **EM.decision_rates(records)}.items():
        b = boot.get(name, (None, None, 0))
        rows.append({"method": method, "condition": condition, "quality_category": quality_category, "unit": unit,
                     "metric": name, "k": v["k"], "n": v["n"], "value": v["value"], "wilson_low": v["ci_low"],
                     "wilson_high": v["ci_high"], "identity_bootstrap_low": b[0], "identity_bootstrap_high": b[1],
                     "n_identities": len({r["identity"] for r in records})})
    return rows


def _tar(recs):
    g = [r for r in recs if r["is_genuine"]]
    return None if not g else sum(1 for r in g if r["action"] == ACCEPT and r["predicted"] == r["true_label"]) / len(g)


def _far(recs):
    u = [r for r in recs if not r["is_genuine"]]
    return None if not u else sum(1 for r in u if r["action"] == ACCEPT) / len(u)


def _unresolved(recs):
    return None if not recs else sum(1 for r in recs if r["action"] not in (ACCEPT, REJECT)) / len(recs)


def paired_ablation(records: List[Dict[str, Any]], without: str, with_: str, n_boot: int, seed: int) -> List[Dict[str, Any]]:
    """Paired identity-level bootstrap of metric(with) - metric(without) on the same units."""
    a = {(r["condition"], r["unit_id"]): r for r in records if r["method"] == without}
    b = {(r["condition"], r["unit_id"]): r for r in records if r["method"] == with_}
    keys = sorted(set(a) & set(b))
    pairs = [(a[k], b[k]) for k in keys]
    rows = []
    for metric, fn, higher_is_better in (("TAR", _tar, True), ("FAR", _far, False), ("unresolved_rate", _unresolved, False)):
        va, vb = fn([p[0] for p in pairs]), fn([p[1] for p in pairs])
        diff = None if va is None or vb is None else vb - va

        def stat(sample):
            x, y = fn([p[0] for p in sample]), fn([p[1] for p in sample])
            return None if x is None or y is None else y - x

        lo, hi, nb = EM.cluster_bootstrap_ci(pairs, lambda p: p[0]["identity"], stat, n_boot, seed)
        if diff is None:
            verdict = "not computable (no units of the required kind)"
        elif lo is None:
            verdict = "no interval (fewer than 2 identities)"
        elif lo > 0 or hi < 0:
            better = (diff > 0) == higher_is_better
            verdict = "improves" if better else "worsens"
        else:
            verdict = "no meaningful change detected (95% CI includes 0)"
        rows.append({"without": without, "with": with_, "metric": metric, "n_units": len(pairs),
                     "n_identities": len({p[0]["identity"] for p in pairs}), "value_without": va, "value_with": vb,
                     "difference": diff, "ci_low": lo, "ci_high": hi, "bootstrap_replicates": nb, "verdict": verdict})
    return rows


# ================================================================ outputs
def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str), encoding="utf-8")


def _plots(run_dir: Path, rows: List[Dict[str, Any]], rocs: Dict[str, Dict], records: List[Dict[str, Any]],
           pv: Dict[str, List[float]], stage_rows: List[Dict[str, Any]], run_id: str) -> List[str]:
    """Charts drawn ONLY from the recorded rows of this run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made = []
    pdir = run_dir / "plots"
    pdir.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(pdir / name, dpi=120)
        plt.close(fig)
        made.append(f"plots/{name}")

    if rocs:
        fig, ax = plt.subplots(figsize=(6, 5))
        for cond, r in rocs.items():
            ax.plot(r["far"], r["dir"], label=f"{cond} (AUC {r['auc']:.3f}, n={r['n_genuine']}/{r['n_unknown']})")
        ax.set_xlabel("FAR (unknown probes accepted)")
        ax.set_ylabel("DIR (genuine probes correctly identified)")
        ax.set_title(f"Open-set ROC, Baseline 1 score\nrun {run_id}", fontsize=9)
        ax.legend(fontsize=6)
        save(fig, "roc_by_condition.png")

    def metric(method, cond, name, unit_filter=None):
        for r in rows:
            if r["method"] == method and r["condition"] == cond and r["metric"] == name and r["quality_category"] == "all":
                return r
        return None

    conds = list(dict.fromkeys(r["condition"] for r in rows))
    for name in ("TAR", "FAR"):
        fig, ax = plt.subplots(figsize=(7, 4))
        xs = np.arange(len(METHODS))
        vals = [metric(m, "original", name) for m in METHODS]
        y = [v["value"] if v and v["value"] is not None else np.nan for v in vals]
        err = [[(v["value"] - v["wilson_low"]) if v and v["value"] is not None else 0 for v in vals],
               [(v["wilson_high"] - v["value"]) if v and v["value"] is not None else 0 for v in vals]]
        ax.bar(xs, y, yerr=err, capsize=3, color="#1f4e79")
        ax.set_xticks(xs)
        ax.set_xticklabels(METHODS, rotation=35, ha="right", fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_ylabel(f"{name} (Wilson 95% CI)")
        ax.set_title(f"{name} on original images, run {run_id}", fontsize=9)
        save(fig, f"method_comparison_{name}.png")

        fig, ax = plt.subplots(figsize=(8, 4))
        for m in METHODS:
            ys = [(metric(m, c, name) or {}).get("value") for c in conds]
            ax.plot(range(len(conds)), [np.nan if v is None else v for v in ys], marker="o", label=m)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(conds, rotation=40, ha="right", fontsize=7)
        ax.set_ylim(0, 1)
        ax.set_ylabel(name)
        ax.set_title(f"{name} by degradation condition, run {run_id}", fontsize=9)
        ax.legend(fontsize=6)
        save(fig, f"robustness_{name}.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    acts = ["ACCEPT", "REJECT", "ENHANCE_AND_RETRY", "CAPTURE_ANOTHER_FRAME", "NO_FACE"]
    bottom = np.zeros(len(METHODS))
    for a in acts:
        share = []
        for m in METHODS:
            rs = [r for r in records if r["method"] == m and r["condition"] == "original"]
            share.append(sum(1 for r in rs if r["action"] == a) / len(rs) if rs else 0)
        ax.bar(range(len(METHODS)), share, bottom=bottom, label=a)
        bottom += np.asarray(share)
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels(METHODS, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("share of final decisions")
    ax.set_title(f"Final actions on original images, run {run_id}", fontsize=9)
    ax.legend(fontsize=6)
    save(fig, "decision_rates.png")

    if any(pv.values()):
        fig, ax = plt.subplots(figsize=(6, 4))
        for label, vals in pv.items():
            if vals:
                ax.hist(vals, bins=20, range=(0, 1), alpha=0.6, label=f"{label} (n={len(vals)})")
        ax.axvline(config.CONFORMAL["alpha"], color="k", linestyle="--", label=f"alpha={config.CONFORMAL['alpha']}")
        ax.set_xlabel("conformal p-value (original images, pooled calibration)")
        ax.set_ylabel("count")
        ax.set_title(f"P-value distribution, run {run_id}", fontsize=9)
        ax.legend(fontsize=7)
        save(fig, "pvalue_histogram.png")

    stages = [s for s in ("detection", "embedding", "quality", "enhancement", "embedding_enhanced")
              if any(r["stage"] == s for r in stage_rows)]
    if stages:
        fig, ax = plt.subplots(figsize=(6, 4))
        med = [EM.summary_stats(r["latency_ms"] for r in stage_rows if r["stage"] == s)["median"] for s in stages]
        p95 = [EM.summary_stats(r["latency_ms"] for r in stage_rows if r["stage"] == s)["p95"] for s in stages]
        x = np.arange(len(stages))
        ax.bar(x - 0.2, med, 0.4, label="median")
        ax.bar(x + 0.2, p95, 0.4, label="95th percentile")
        ax.set_xticks(x)
        ax.set_xticklabels(stages, rotation=20, fontsize=8)
        ax.set_ylabel("ms per call (measured, CPU)")
        ax.set_title(f"Stage latency, run {run_id}", fontsize=9)
        ax.legend(fontsize=7)
        save(fig, "latency_by_stage.png")
    return made


# ================================================================== runner
@dataclass
class RunResult:
    run_dir: Path
    status: str
    files: List[str]
    summary: Dict[str, Any]


def run_experiment(dataset_root: Optional[Path] = None, results_dir: Optional[Path] = None,
                   cache: Optional[ModelCache] = None, overrides: Optional[Dict[str, Any]] = None,
                   conditions: Optional[List[Condition]] = None, run_id: Optional[str] = None) -> RunResult:
    """Run the full evaluation on a real dataset and write every output under results/<run_id>/.

    Raises:
        DatasetError: no documented, consented, usable dataset.
        LeakageError: identity or image overlap.
    """
    exp = dict(config.EXPERIMENT)
    if overrides:
        exp.update(overrides)
    root = Path(dataset_root or exp["dataset_root"])
    card = DatasetCard.load(root)
    conds = conditions or (DEFAULT_CONDITIONS if not exp.get("conditions") else
                           [c for c in DEFAULT_CONDITIONS if c.name in set(exp["conditions"])])
    if conds[0].name != "original":
        conds = [c for c in DEFAULT_CONDITIONS if c.name == "original"] + [c for c in conds if c.name != "original"]
    fp_before = config_fingerprint()
    run_id = run_id or datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
    run_dir = Path(results_dir or config.RESULTS_DIR) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    seed, n_boot = int(exp["seed"]), int(exp["bootstrap_samples"])
    policy = DecisionPolicy.from_config()

    cache = cache or ModelCache()
    mon = ResourceMonitor()
    _ = cache.detector, cache.model  # loaded once and reused for every image
    load_records = dict(cache.load_records)
    extractor = FeatureExtractor(cache, seed, mon)

    # ---- 1. scan + label-free quality control on originals
    files, exclusions = scan_dataset(root)
    refs: Dict[str, List[ImageRef]] = {}
    originals: Dict[str, np.ndarray] = {}
    seen_hash: Dict[str, str] = {}
    for ident, paths in files.items():
        for p in paths:
            rel = p.relative_to(root).as_posix()
            try:
                rgb, sha = load_image_file(p)
            except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
                exclusions.append({"identity": ident, "item": rel, "reason": f"unreadable image ({type(exc).__name__})"})
                continue
            if sha in seen_hash:
                exclusions.append({"identity": ident, "item": rel, "reason": f"duplicate of an image of {seen_hash[sha]}"})
                continue
            det = detect_faces(rgb, detector=cache.detector)
            if not det.ok or det.num_faces != 1:
                exclusions.append({"identity": ident, "item": rel,
                                   "reason": det.error if not det.ok else f"original has {det.num_faces} faces (exactly one required)"})
                continue
            seen_hash[sha] = ident
            refs.setdefault(ident, []).append(ImageRef(ident, rel, sha))
            originals[sha] = rgb
    for ident in files:
        if ident not in refs:
            exclusions.append({"identity": ident, "item": ident, "reason": "no usable image after quality control"})

    explicit = None
    if (root / "split.json").is_file():
        explicit = json.loads((root / "split.json").read_text(encoding="utf-8"))
    split = make_split(refs, exp, explicit)
    leak = leakage_report(split)

    # ---- 2. gallery + calibration (original and enhanced), in memory only
    vecs, labels = [], []
    for ident in split.gallery:
        for r in split.enroll[ident]:
            f = extractor.extract(r, originals[r.sha256], "enrollment", conds[0])
            vecs.append(f.vec)
            labels.append(ident)
    db = EnrollmentDB(np.stack(vecs).astype(np.float32), labels, config.RECOGNITION["pretrained"])
    cal_in, cal_in_enh = [], []
    for ident in split.calibration:
        for r in split.calibration_images[ident]:
            f = extractor.extract(r, originals[r.sha256], "calibration", conds[0])
            if not f.ok:
                exclusions.append({"identity": ident, "item": r.relpath, "reason": f"calibration image: {f.error}"})
                continue
            extractor.enhance(f)
            cal_in.append(CalibrationInput(r.image_id, ident, f.vec, f.category))
            cal_in_enh.append(CalibrationInput(r.image_id, ident, f.enh_vec,
                                               f.enh_quality.category if f.enh_quality is not None else None))
    cal = build_calibration_set(cal_in, db, {"preprocessing": "original face crops, no enhancement"}).calibration_set
    cal_enh = build_calibration_set(cal_in_enh, db, {"preprocessing": "adaptive enhancement (Step 5) on every crop"}).calibration_set
    world = World(db, cal, cal_enh, policy, float(exp["fixed_threshold"]), exp["conformal_mode"], extractor)

    # ---- 3. probes under every condition
    records: List[Dict[str, Any]] = []
    deg_rows: List[Dict[str, Any]] = []
    similarity_rows: List[Dict[str, Any]] = []
    roc_input: Dict[str, Dict[str, list]] = {}
    pvals: Dict[str, Dict[str, list]] = {}
    gallery_index = {lab: i for i, lab in enumerate(db.labels)}
    seq_len = config.SEQUENTIAL["max_frames"]
    for cond in conds:
        roc = roc_input.setdefault(cond.name, {"g": [], "ok": [], "u": []})
        pv = pvals.setdefault(cond.name, {"genuine": [], "unknown": [], "unknown_first_per_identity": []})
        for is_genuine, group in ((True, split.genuine_probes), (False, split.unknown_probes)):
            for ident in sorted(group):
                feats = []
                for j, r in enumerate(group[ident]):
                    f = extractor.extract(r, originals[r.sha256], "genuine_probe" if is_genuine else "unknown_probe", cond)
                    feats.append(f)
                    deg_rows.append({"condition": cond.name, "image_id": r.image_id, "role": f.role, "detected": f.ok,
                                     "quality_category": f.category,
                                     "blur": f.quality.blur_score if f.quality else None,
                                     "brightness": f.quality.brightness if f.quality else None,
                                     "contrast": f.quality.contrast if f.quality else None,
                                     **{k: v for k, v in f.degradation.items() if k not in ("name",)}})
                    records.extend(evaluate_single(world, f, is_genuine))
                    if f.ok:
                        comp = compare_to_enrolled(f.vec, db, threshold=None)
                        cf = cal.evaluate_score(nonconformity_from_similarity(comp.best_score), POOLED)
                        if is_genuine:
                            roc["g"].append(comp.best_score)
                            roc["ok"].append(comp.best_label == ident)
                            pv["genuine"].append(cf.p_value)
                            extractor.enhance(f)
                            rows_true = db.embeddings[[i for i, l in enumerate(db.labels) if l == ident]]
                            own = float(np.max(rows_true @ f.vec))      # best cosine to the true identity
                            own_e = float(np.max(rows_true @ f.enh_vec))
                            similarity_rows.append({"condition": cond.name, "identity": ident, "image_id": r.image_id,
                                                    "quality_category": f.category, "sim_true_original": own,
                                                    "sim_true_enhanced": own_e, "enhancement_methods": f.enh_applied})
                        else:
                            roc["u"].append(comp.best_score)
                            pv["unknown"].append(cf.p_value)
                            if j == 0:
                                pv["unknown_first_per_identity"].append(cf.p_value)
                for k in range(0, len(feats), seq_len):
                    chunk = feats[k:k + seq_len]
                    records.extend(evaluate_sequence(world, chunk, is_genuine, f"seq_{ident}_{k // seq_len}"))
    fp_after = config_fingerprint()
    if fp_after != fp_before:
        raise RuntimeError("Decision-relevant configuration changed during the run; results are void.")

    # ---- 4. metrics
    metric_rows: List[Dict[str, Any]] = []
    for cond in conds:
        for m in METHODS + ("P_single_first_frame",):
            rs = [r for r in records if r["method"] == m and r["condition"] == cond.name]
            if not rs:
                continue
            unit = "sequence" if m in MULTI_METHODS or m == "P_single_first_frame" else "image"
            metric_rows += _metrics_rows(rs, m, cond.name, unit, n_boot if cond.name == "original" else 0, seed)
            for cat in QUALITY_CATEGORIES:
                rc = [r for r in rs if r["quality_category"] == cat]
                if rc:
                    metric_rows += _metrics_rows(rc, m, cond.name, unit, 0, seed, quality_category=cat)
    rocs = {}
    roc_rows = []
    for cname, d in roc_input.items():
        r = EM.open_set_roc(d["g"], d["ok"], d["u"])
        if r is not None:
            rocs[cname] = r
            roc_rows += [{"condition": cname, "far": a, "dir": b, "threshold": t} for a, b, t in zip(r["far"], r["dir"], r["thresholds"])]
    roc_summary = [{"condition": c, "auc": r["auc"], "eer": r["eer"], "n_genuine": r["n_genuine"],
                    "n_unknown": r["n_unknown"], "rank1_errors": r["rank1_errors"],
                    "note": "score = max cosine similarity (Baseline 1). The pooled conformal p-value is a monotone "
                            "transform of the same score, so its ROC is the same ranking."} for c, r in rocs.items()]
    alpha = config.CONFORMAL["alpha"]
    conformal_rows = []
    for cname, d in pvals.items():
        for subset in ("unknown", "unknown_first_per_identity"):
            chk = EM.conformal_empirical_check(d[subset], alpha)
            conformal_rows.append({"condition": cname, "subset": subset, "calibration_n": len(cal), "alpha": alpha,
                                   **{f"share_p_le_alpha_{k}": v for k, v in chk["share_p_le_alpha"].items()},
                                   "histogram_counts": chk["histogram_counts"]})
    need = required_samples()
    cat_counts = cal.counts_by_category()
    by_cat = []
    for cat in QUALITY_CATEGORIES:
        rs = [r for r in records if r["method"] == "P_single" and r["condition"] == "original" and not r["is_genuine"]
              and r["quality_category"] == cat and r["similarity"] is not None]
        if cat_counts.get(cat, 0) < need:
            by_cat.append({"quality_category": cat, "calibration_n": cat_counts.get(cat, 0), "required": need,
                           "status": "not computed: too few calibration samples in this category", "n_test": len(rs)})
            continue
        ps = [cal.evaluate_score(nonconformity_from_similarity(r["similarity"]), QUALITY, cat).p_value for r in rs]
        chk = EM.conformal_empirical_check(ps, alpha)
        by_cat.append({"quality_category": cat, "calibration_n": cat_counts[cat], "required": need, "status": "computed",
                       "n_test": len(rs), **{f"share_p_le_alpha_{k}": v for k, v in chk["share_p_le_alpha"].items()}})
    ablation_rows = []
    for comp_name, without, with_, unit in ABLATIONS:
        for cond in conds:
            sub = [r for r in records if r["condition"] == cond.name]
            for row in paired_ablation(sub, without, with_, n_boot if cond.name == "original" else 0, seed):
                ablation_rows.append({"component": comp_name, "unit": unit, "condition": cond.name, **row})
    consistency = []
    for cond in conds:
        groups = {r["unit_id"]: r["frame_actions"] for r in records
                  if r["method"] == "P_multi" and r["condition"] == cond.name and r.get("frame_actions")}
        c = EM.decision_consistency(groups)
        consistency.append({"condition": cond.name, "method": "P_multi", "per_frame_decision_consistency": c["value"],
                            "n_sequences": c["n_groups"]})
    enh_rows = []
    for cond in conds:
        rs = [r for r in similarity_rows if r["condition"] == cond.name]
        if not rs:
            continue
        d = [r["sim_true_enhanced"] - r["sim_true_original"] for r in rs]
        lo, hi, _ = EM.cluster_bootstrap_ci(list(zip(rs, d)), lambda x: x[0]["identity"],
                                            lambda s: float(np.mean([x[1] for x in s])) if s else None,
                                            n_boot if cond.name == "original" else min(n_boot, 500), seed)
        enh_rows.append({"condition": cond.name, "n_genuine_probes": len(rs),
                         "mean_sim_true_original": float(np.mean([r["sim_true_original"] for r in rs])),
                         "mean_sim_true_enhanced": float(np.mean([r["sim_true_enhanced"] for r in rs])),
                         "mean_difference": float(np.mean(d)), "identity_bootstrap_low": lo, "identity_bootstrap_high": hi,
                         "share_enhancement_applied": float(np.mean([bool(r["enhancement_methods"]) for r in rs]))})
    stage_summary = []
    for s in sorted({r["stage"] for r in extractor.stage_log}):
        sr = [r for r in extractor.stage_log if r["stage"] == s]
        lat = EM.summary_stats(r["latency_ms"] for r in sr)
        cpu = EM.summary_stats(r["process_cpu_percent"] for r in sr if r["cpu_reliable"])
        rss = EM.summary_stats(r["process_rss_mb"] for r in sr)
        stage_summary.append({"stage": s, **{f"latency_ms_{k}": v for k, v in lat.items()},
                              "cpu_percent_mean_reliable_only": cpu["mean"], "n_cpu_reliable": cpu["n"],
                              "rss_mb_median": rss["median"], "rss_mb_max": rss["max"]})
    budget = []
    for m in METHODS:
        rs = [r for r in records if r["method"] == m]
        budget.append({"method": m, "unit": "sequence" if m in MULTI_METHODS else "image", "n_decisions": len(rs),
                       "frames_per_decision_mean": float(np.mean([r["frames_used"] for r in rs])) if rs else None,
                       "enhancement_calls_per_decision_mean": float(np.mean([r["enhancement_calls"] for r in rs])) if rs else None,
                       **{f"compute_ms_{k}": v for k, v in EM.summary_stats(r["compute_ms"] for r in rs).items()}})

    # ---- 5. write outputs
    manifest = {
        "dataset_card": asdict(card), "dataset_root_name": root.name, "split": split.summary(),
        "exclusions": exclusions, "n_exclusions": len(exclusions),
        "calibration": {"n": len(cal), "n_enhanced": len(cal_enh), "identities": len(cal.identities),
                        "by_quality_category": cat_counts, "required_per_set": need},
        "quality_categories_of_probes": {c.name: {(cat or "NOT_ASSESSED_no_face"): sum(
            1 for r in deg_rows if r["condition"] == c.name and r["quality_category"] == cat)
            for cat in list(QUALITY_CATEGORIES) + [None]} for c in conds},
    }
    exp_config = {
        "run_id": run_id, "created_utc": datetime.now(timezone.utc).isoformat(), "experiment": exp,
        "conditions": [c.to_dict() for c in conds], "methods": METHOD_DESCRIPTIONS, "ablations": ABLATIONS,
        "policy": policy.to_dict(), "config_fingerprint": fp_before,
        "config_snapshot": {k: getattr(config, k) for k in ("DETECTION", "RECOGNITION", "OPEN_SET", "QUALITY",
                                                            "ENHANCEMENT", "CONFORMAL", "DECISION_POLICY", "SEQUENTIAL")},
        "versions": _versions(), "device": device_info(), "model_load": load_records,
    }
    probe_rows = [{k: v for k, v in r.items() if k != "frame_actions"} for r in records]
    _write_json(run_dir / "experiment_config.json", exp_config)
    _write_json(run_dir / "dataset_manifest.json", manifest)
    _write_json(run_dir / "leakage_report.json", leak)
    _write_csv(run_dir / "metrics.csv", metric_rows)
    _write_csv(run_dir / "per_decision_records.csv", probe_rows)
    _write_csv(run_dir / "degradation_and_quality.csv", deg_rows)
    _write_csv(run_dir / "roc_points.csv", roc_rows)
    _write_csv(run_dir / "roc_summary.csv", roc_summary)
    _write_csv(run_dir / "conformal_empirical.csv", conformal_rows)
    _write_csv(run_dir / "conformal_by_quality_category.csv", by_cat)
    _write_csv(run_dir / "ablation.csv", ablation_rows)
    _write_csv(run_dir / "decision_consistency.csv", consistency)
    _write_csv(run_dir / "enhancement_similarity.csv", enh_rows)
    _write_csv(run_dir / "resource_stages.csv", stage_summary)
    _write_csv(run_dir / "computational_budget.csv", budget)
    plots = _plots(run_dir, metric_rows, rocs, records,
                   {"unknown probes": pvals["original"]["unknown"], "genuine probes": pvals["original"]["genuine"]},
                   extractor.stage_log, run_id)
    files_written = sorted(p.relative_to(run_dir).as_posix() for p in run_dir.rglob("*") if p.is_file())
    status = _status_markdown(run_id, card, split, manifest, files_written, by_cat)
    (run_dir / "STATUS.md").write_text(status, encoding="utf-8")
    files_written.append("STATUS.md")
    return RunResult(run_dir, "COMPLETED", files_written,
                     {"split": split.summary(), "n_records": len(records), "n_exclusions": len(exclusions), "plots": plots})


def _versions() -> Dict[str, Any]:
    import cv2

    out = {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__}
    for mod in ("torch", "facenet_pytorch", "matplotlib"):
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "unknown")
        except ImportError:
            out[mod] = None
    return out


def _status_markdown(run_id, card, split, manifest, files, by_cat) -> str:
    s = split.summary()
    lines = [f"# Experiment run {run_id}", "",
             "Status: COMPLETED on the dataset described by its dataset card below. The runner cannot verify that "
             "the data are real or that consent was obtained; it relies on the card.", "",
             f"Dataset: {card.name} ({card.source}); licence: {card.license}.",
             f"Consent statement: {card.consent_statement}", "",
             f"Identities: gallery {s['identities'][GALLERY]}, calibration {s['identities'][CALIBRATION]}, "
             f"unknown test {s['identities'][TEST_UNKNOWN]}.",
             f"Images: {json.dumps(s['images'])}.", f"Exclusions: {manifest['n_exclusions']} (see dataset_manifest.json).", "",
             "Quality-category conformal checks:"]
    lines += [f"- {r['quality_category']}: {r['status']} (calibration n = {r['calibration_n']})" for r in by_cat]
    lines += ["", "Files:"] + [f"- {f}" for f in files]
    lines += ["", "All numbers come from this run's records. Thresholds are provisional and were not tuned on test data.",
              "Conformal p-values are not identity probabilities, and the empirical checks are not a FAR guarantee."]
    return "\n".join(lines) + "\n"


# ================================================================== pending
def write_pending(results_dir: Optional[Path] = None, reason: str = "") -> Path:
    """Record that no real-data evaluation was run. Writes NO metrics and NO charts."""
    rdir = Path(results_dir or config.RESULTS_DIR)
    rdir.mkdir(parents=True, exist_ok=True)
    plan = {
        "status": "PENDING: no documented, consented dataset was available, so no experiment was run.",
        "reason": reason, "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "planned_experiment": {k: str(v) for k, v in config.EXPERIMENT.items()},
        "planned_conditions": [c.to_dict() for c in DEFAULT_CONDITIONS], "planned_methods": METHOD_DESCRIPTIONS,
        "planned_ablations": ABLATIONS,
    }
    _write_json(rdir / "PENDING_experiment_plan.json", plan)
    (rdir / "PENDING.md").write_text(
        "# Experimental evaluation: PENDING\n\n"
        "No real-data experiment has been run, so there are **no results, metrics or charts** in this folder.\n\n"
        f"Reason: {reason}\n\n"
        "To run the evaluation, place a documented, consented dataset at "
        f"`{config.EXPERIMENT['dataset_root']}` (one folder per pseudonymous identity plus `dataset_card.json`) and run:\n\n"
        "```\nvenv\\Scripts\\activate.bat\npython -m modules.experiment_runner check\npython -m modules.experiment_runner run\n```\n\n"
        "`PENDING_experiment_plan.json` records the planned configuration.\n", encoding="utf-8")
    return rdir / "PENDING.md"


def check_dataset(dataset_root: Optional[Path] = None) -> Dict[str, Any]:
    """Validate a dataset without loading models: card, folders, counts. Never raises for a missing dataset."""
    root = Path(dataset_root or config.EXPERIMENT["dataset_root"])
    out: Dict[str, Any] = {"dataset_root": str(root), "ready": False}
    try:
        card = DatasetCard.load(root)
        files, excl = scan_dataset(root)
    except DatasetError as exc:
        out["problem"] = str(exc)
        return out
    out.update({"card": asdict(card), "identities": len(files), "images": sum(len(v) for v in files.values()),
                "pre_check_exclusions": excl, "ready": len(files) >= 3})
    if len(files) < 3:
        out["problem"] = "At least 3 identities are needed (gallery, calibration, unknown test)."
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Step 12 experimental evaluation (local, CPU).")
    sub = parser.add_subparsers(dest="command", required=True)
    p_check = sub.add_parser("check", help="Validate the dataset (no models, no results written)")
    p_check.add_argument("--dataset", default=None)
    p_run = sub.add_parser("run", help="Run the full evaluation and write results/<run_id>/")
    p_run.add_argument("--dataset", default=None)
    p_run.add_argument("--conditions", nargs="*", default=None, help="Subset of condition names (original is always included)")
    p_run.add_argument("--max-identities", type=int, default=None)
    sub.add_parser("pending", help="Write results/PENDING.md (no data available)")
    args = parser.parse_args()

    if args.command == "check":
        print(json.dumps(check_dataset(Path(args.dataset) if args.dataset else None), indent=2, default=str))
    elif args.command == "pending":
        print(f"Wrote {write_pending(reason='Explicitly marked pending by the user.')}")
    else:
        info = check_dataset(Path(args.dataset) if args.dataset else None)
        if not info["ready"]:
            path = write_pending(reason=info.get("problem", "dataset not ready"))
            print(f"No experiment was run: {info.get('problem')}\nWrote {path}")
        else:
            ov = {}
            if args.conditions:
                ov["conditions"] = args.conditions
            if args.max_identities:
                ov["max_identities"] = args.max_identities
            try:
                res = run_experiment(Path(args.dataset) if args.dataset else None, overrides=ov)
            except (DatasetError, LeakageError) as exc:
                path = write_pending(reason=f"{type(exc).__name__}: {exc}")
                print(f"No experiment results were produced: {exc}\nWrote {path}")
            else:
                print(f"{res.status}: {res.run_dir}")
                print(json.dumps(res.summary, indent=2, default=str))
