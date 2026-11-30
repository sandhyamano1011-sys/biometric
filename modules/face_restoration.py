"""AI face restoration with a pretrained GFPGAN v1.4 model (ONNX, run with onnxruntime).

Pipeline for one image (all in memory; the input array is never modified):
    validate -> detect faces (existing MTCNN module) -> measure face quality (existing Step 4)
    -> align the chosen face to the 512 x 512 FFHQ template using the MTCNN landmarks
    -> GFPGAN -> paste the restored face back into the (optionally upscaled) image
    -> measure the restored face with the same quality code.

IMPORTANT: GFPGAN GENERATES plausible facial detail. The restored face can differ from the real
person. Nothing here decides identity; see ui/services.restoration_comparison for how recognition
results on restored images are kept advisory.

No model is trained here. Run `python -m modules.face_restoration --download` once to fetch the weights.

Licence notes: GFPGAN code is Apache-2.0 (TencentARC/GFPGAN). The weights were trained on FFHQ;
check the licences of the weights and of the ONNX export you use before any commercial use.
"""
from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import config
from modules.face_detection import Face, detect_faces
from modules.image_quality import QualityResult, assess_image_quality

logger = logging.getLogger(__name__)

# Five-point FFHQ 512 template (left eye, right eye, nose, left mouth, right mouth), as fractions.
_TEMPLATE_512 = np.array([[0.37691676, 0.46864664], [0.62285697, 0.46912813], [0.50123859, 0.61331904],
                          [0.43364461, 0.73521390], [0.57649140, 0.73458310]], dtype=np.float32)

LIMITATION = ("AI restoration invents plausible facial detail that was not captured by the camera. A restored face "
              "can look sharper and still differ from the real person, so it is never proof of identity.")


class RestorationError(RuntimeError):
    """Restoration could not be run (model missing, load failure, out of memory, ...)."""


@dataclass
class RestorationResult:
    """Outcome of one restoration attempt. `ok` is True only if a restored image was really produced."""

    ok: bool = False
    error: Optional[str] = None
    restored: Optional[np.ndarray] = None            # full restored image, uint8 RGB
    restored_face: Optional[np.ndarray] = None       # restored 512 x 512 face as produced by the model
    original_face: Optional[np.ndarray] = None       # original face crop (unchanged pixels)
    restored_face_crop: Optional[np.ndarray] = None  # restored face cut from `restored` (same box as the original crop)
    original_size: Tuple[int, int] = (0, 0)          # (width, height)
    restored_size: Tuple[int, int] = (0, 0)
    upscale_factor: int = 1
    faces_found: int = 0
    face_index: Optional[int] = None
    quality_before: Optional[QualityResult] = None   # face crop of the original image
    quality_after: Optional[QualityResult] = None    # face crop of the restored image
    image_quality_before: Optional[QualityResult] = None  # whole image
    image_quality_after: Optional[QualityResult] = None
    processing_ms: Optional[float] = None            # restoration only (align + model + paste back)
    model_ms: Optional[float] = None                 # model inference only
    provider: Optional[str] = None
    cpu_percent: Optional[float] = None              # process CPU, 100 = one core busy
    memory_rss_mb: Optional[float] = None
    memory_delta_mb: Optional[float] = None
    model_load_ms: Optional[float] = None            # only set on the call that loaded the model
    notes: List[str] = field(default_factory=list)
    limitation: str = LIMITATION


# ------------------------------------------------------------------ model
_session: Any = None
_session_provider: Optional[str] = None


def model_path() -> Path:
    return Path(config.RESTORATION["model_path"])


def model_available() -> bool:
    p = model_path()
    return p.is_file() and p.stat().st_size == config.RESTORATION["model_size_bytes"]


def setup_instructions() -> str:
    return (f"The GFPGAN weights are missing at {model_path()}. Download them once with "
            f"`python -m modules.face_restoration --download` (about "
            f"{config.RESTORATION['model_size_bytes'] / 1e6:.0f} MB) or place the file there manually.")


def download_model(force: bool = False) -> Path:
    """Download and verify the weights (the only network access in this module). Explicit call only."""
    import urllib.request

    path = model_path()
    if model_available() and not force:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(config.RESTORATION["model_url"], tmp)
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest().upper()
        if digest != config.RESTORATION["model_sha256"].upper():
            raise RestorationError(f"Downloaded file failed the SHA-256 check ({digest}).")
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def load_restorer(force_reload: bool = False):
    """Load (once) and return the onnxruntime session. Raises RestorationError with a readable message."""
    global _session, _session_provider
    if _session is not None and not force_reload:
        return _session
    if not model_available():
        raise RestorationError(setup_instructions())
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RestorationError("onnxruntime is not installed. Run: pip install onnxruntime") from exc
    try:
        import psutil
        free = psutil.virtual_memory().available / 1048576
        need = config.RESTORATION["min_free_memory_mb"]
        if need and free < need:
            raise RestorationError(f"Only {free:.0f} MB of free memory; loading the model needs about {need:.0f} MB. "
                                   "Close other programs and try again.")
    except ImportError:
        pass
    available = ort.get_available_providers()
    providers = [p for p in config.RESTORATION["providers"] if p in available] or ["CPUExecutionProvider"]
    try:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        _session = ort.InferenceSession(str(model_path()), sess_options=opts, providers=providers)
    except MemoryError as exc:
        raise RestorationError("Not enough memory to load the restoration model.") from exc
    except Exception as exc:
        raise RestorationError(f"The restoration model could not be loaded ({type(exc).__name__}: {exc}).") from exc
    _session_provider = _session.get_providers()[0]
    return _session


def set_restorer(session: Any, provider: str = "injected") -> None:
    """Inject a session (tests) or reset with None."""
    global _session, _session_provider
    _session, _session_provider = session, provider if session is not None else None


# ---------------------------------------------------------------- helpers
def _to_u8_rgb(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("Expected a uint8 RGB image array of shape (H, W, 3).")
    return arr


def _align_matrix(landmarks: np.ndarray, size: int) -> np.ndarray:
    import cv2

    m, _ = cv2.estimateAffinePartial2D(landmarks.astype(np.float32), _TEMPLATE_512 * size, method=cv2.LMEDS)
    if m is None or not np.all(np.isfinite(m)):
        raise RestorationError("Could not align the face from its landmarks.")
    return m


def _run_model(session: Any, aligned_rgb: np.ndarray) -> np.ndarray:
    x = aligned_rgb.astype(np.float32) / 255.0
    x = ((x - 0.5) / 0.5).transpose(2, 0, 1)[None]
    name = session.get_inputs()[0].name
    out = session.run(None, {name: np.ascontiguousarray(x)})[0]
    out = np.asarray(out)[0].transpose(1, 2, 0)
    if not np.all(np.isfinite(out)):
        raise RestorationError("The model produced invalid values (NaN/Inf).")
    return np.clip((out + 1.0) / 2.0 * 255.0, 0, 255).round().astype(np.uint8)


def _paste_back(base: np.ndarray, restored_512: np.ndarray, m: np.ndarray, blend: float) -> np.ndarray:
    import cv2

    h, w = base.shape[:2]
    size = restored_512.shape[0]
    inv = cv2.invertAffineTransform(m)
    warped = cv2.warpAffine(restored_512, inv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = np.zeros((size, size), np.float32)
    pad = int(size * 0.08)
    mask[pad:size - pad, pad:size - pad] = 1.0
    mask = cv2.GaussianBlur(mask, (0, 0), size * 0.04)
    mask = cv2.warpAffine(mask, inv, (w, h), flags=cv2.INTER_LINEAR)[..., None] * float(blend)
    out = base.astype(np.float32) * (1 - mask) + warped.astype(np.float32) * mask
    return np.clip(out, 0, 255).round().astype(np.uint8)


def _crop(rgb: np.ndarray, box: Tuple[float, float, float, float], scale: float = 1.0) -> Optional[np.ndarray]:
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = (int(round(v * scale)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None
    return rgb[y1:y2, x1:x2].copy()


# ------------------------------------------------------------------- main
def restore_face_image(rgb: Any, face_index: Optional[int] = None, detector: Any = None,
                       session: Any = None) -> RestorationResult:
    """Restore the main (or chosen) face in an RGB image. Never raises; failures are in `error`.

    The input array is not modified. `ok` is True only if the model ran and produced a valid image.
    """
    res = RestorationResult()
    try:
        src = _to_u8_rgb(rgb)
    except ValueError as exc:
        res.error = str(exc)
        return res
    res.original_size = (src.shape[1], src.shape[0])
    res.image_quality_before = assess_image_quality(src, color_order="RGB")

    det = detect_faces(src, detector=detector)
    if not det.ok:
        res.error = f"Face detection failed: {det.error}"
        return res
    res.faces_found = det.num_faces
    if det.num_faces == 0:
        res.error = "No face was detected, so there is nothing to restore."
        return res
    idx = int(np.argmax([f.confidence for f in det.faces])) if face_index is None else int(face_index)
    if not 0 <= idx < det.num_faces:
        res.error = f"Face number {idx + 1} does not exist; {det.num_faces} face(s) were found."
        return res
    face: Face = det.faces[idx]
    res.face_index = idx
    if not face.landmarks or len(face.landmarks) != 5:
        res.error = "The detected face has no landmarks, so it cannot be aligned for restoration."
        return res

    res.original_face = _crop(src, face.box)
    if res.original_face is None:
        res.error = "The face box lies outside the image."
        return res
    res.quality_before = assess_image_quality(res.original_face, color_order="RGB")

    cfg = config.RESTORATION
    face_w = max(1.0, face.box[2] - face.box[0])
    scale = 1
    if face_w < cfg["min_face_px_for_upscale"]:
        scale = int(min(cfg["max_upscale"], np.ceil(cfg["min_face_px_for_upscale"] / face_w)))
    while scale > 1 and src.shape[0] * src.shape[1] * scale * scale > cfg["max_output_pixels"]:
        scale -= 1
    if src.shape[0] * src.shape[1] > cfg["max_output_pixels"]:
        res.error = "The image is too large to restore within the configured pixel limit."
        return res
    res.upscale_factor = scale
    if scale > 1:
        res.notes.append(f"The face is small ({face_w:.0f} px wide), so the image was enlarged {scale}x (bicubic) "
                         "before restoration. The restored image is therefore larger than the original.")

    try:
        import psutil
        proc = psutil.Process()
        rss0 = proc.memory_info().rss / 1048576
        cpu0 = proc.cpu_times()
    except Exception:
        proc, rss0, cpu0 = None, None, None

    try:
        if session is None:
            t_load = time.perf_counter()
            was_loaded = _session is not None
            session = load_restorer()
            if not was_loaded:
                res.model_load_ms = (time.perf_counter() - t_load) * 1000
        res.provider = _session_provider if session is _session else "injected"

        import cv2
        t0 = time.perf_counter()
        base = src if scale == 1 else cv2.resize(src, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        lm = np.array(face.landmarks, dtype=np.float32) * scale
        size = cfg["model_input_size"]
        m = _align_matrix(lm, size)
        aligned = cv2.warpAffine(base, m, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        t1 = time.perf_counter()
        restored_face = _run_model(session, aligned)
        t2 = time.perf_counter()
        restored = _paste_back(base, restored_face, m, cfg["blend"])
        t3 = time.perf_counter()
    except RestorationError as exc:
        res.error = str(exc)
        return res
    except MemoryError:
        res.error = "Out of memory while restoring. Try a smaller image or close other programs."
        return res
    except Exception as exc:
        msg = str(exc)
        if "memory" in msg.lower() or "alloc" in msg.lower():
            res.error = f"Out of memory while restoring ({type(exc).__name__}). Try a smaller image."
        else:
            res.error = f"Restoration failed ({type(exc).__name__}: {msg})"
        return res

    res.processing_ms = (t3 - t0) * 1000
    res.model_ms = (t2 - t1) * 1000
    if proc is not None:
        try:
            cpu1 = proc.cpu_times()
            busy = (cpu1.user + cpu1.system) - (cpu0.user + cpu0.system)
            res.cpu_percent = busy / max(t3 - t0, 1e-9) * 100.0
            res.memory_rss_mb = proc.memory_info().rss / 1048576
            res.memory_delta_mb = res.memory_rss_mb - rss0
        except Exception:
            pass

    res.restored, res.restored_face = restored, restored_face
    res.restored_size = (restored.shape[1], restored.shape[0])
    res.restored_face_crop = _crop(restored, face.box, scale)
    res.image_quality_after = assess_image_quality(restored, color_order="RGB")
    if res.restored_face_crop is not None:
        res.quality_after = assess_image_quality(res.restored_face_crop, color_order="RGB")
    res.ok = True
    return res


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Face restoration setup and quick test.")
    ap.add_argument("--download", action="store_true", help="download and verify the GFPGAN weights")
    ap.add_argument("--image", help="restore this image and save next to it as *_restored.png")
    args = ap.parse_args()
    if args.download:
        print("Model ready at", download_model())
    if args.image:
        from PIL import Image
        r = restore_face_image(np.asarray(Image.open(args.image).convert("RGB")))
        print("ok" if r.ok else f"failed: {r.error}", f"{r.processing_ms or 0:.0f} ms", r.provider)
        if r.ok:
            out = Path(args.image).with_name(Path(args.image).stem + "_restored.png")
            Image.fromarray(r.restored).save(out)
            print("saved", out)


if __name__ == "__main__":
    _main()
