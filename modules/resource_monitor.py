"""Edge resource monitoring and resource-aware execution (Step 10).

This module MEASURES and REPORTS. It never changes recognition, thresholds, calibration or
decisions. The instrumented pipeline calls the same Step 2-8 functions in the same order as
the uninstrumented code, with timers around them.

What is measured, and how
    Latency       time.perf_counter() before and after each stage (wall-clock, milliseconds).
    Process CPU   time.process_time() before and after: CPU seconds used by THIS process
                  (all threads, user + kernel). Reported as
                      process_cpu_percent = cpu_seconds / wall_seconds * 100
                  so 100 % = one fully busy core. It can exceed 100 % when PyTorch uses
                  several threads. process_cpu_percent_of_machine divides by the logical
                  core count (0-100 % of the whole machine). On Windows the CPU-time clock
                  ticks roughly every 15.6 ms, so stages shorter than cpu_reliable_min_ms are
                  marked cpu_reliable = False.
    System CPU    psutil.cpu_times() snapshots at stage start and end: busy time / total time
                  of all CPUs over the stage, i.e. the whole machine including other programs.
                  None when the stage is shorter than the OS counter resolution. Needs psutil.
    Process memory psutil Process.memory_info().rss: resident memory of this process at the
                  end of the stage, plus the change during the stage. On Windows the peak
                  working set (peak_wset) is also recorded. Needs psutil.
    System memory psutil.virtual_memory(): available and total RAM. Needs psutil.
    Python allocations (optional) tracemalloc peak during the stage. This counts ONLY memory
                  reported to Python's allocation tracer. NumPy arrays are included, but PyTorch
                  tensors (checked in the tests) and other native-library memory are NOT, so it is
                  NOT process memory and must not be compared with RSS.
    Device        PyTorch version, configured device, CUDA availability and device name if
                  present, PyTorch CPU thread count, CPU core counts, OS. No GPU is assumed.
    Model         Load time (measured once; models are cached and reused), parameter count,
                  parameter device and dtype.

Energy
    Latency, CPU use and memory are NOT energy. Energy (joules) = power (watts) x time, and the
    power a laptop draws depends on CPU frequency, voltage, GPU, display, battery state and
    much else that software CPU percentages do not capture. This module therefore reports
    energy_status = "UNAVAILABLE" and energy_joules = None unless a real meter is plugged in
    through the EnergyMeter interface (for example an external USB/inline power meter or a
    supported OS power interface). No wattage is estimated or invented.

Resource policy (config.RESOURCE_POLICY, provisional values)
    "warn" mode reports budget overruns. "enforce" mode additionally stops asking for more
    frames or enhancement once a budget is exceeded, and records that change. Thresholds and
    calibration are never touched. Models are loaded once and reused (ModelCache).

Logging: data/resource_log.jsonl, one JSON line per measured frame or session: timestamp,
device, per-stage latency/CPU/memory, total time, energy status, budget warnings. No images,
embeddings, file paths or identity labels.
"""
from __future__ import annotations

import json
import logging
import math
import os
import platform
import statistics
import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np

import config

logger = logging.getLogger(__name__)

try:  # optional dependency
    import psutil  # type: ignore
except ImportError:  # pragma: no cover - exercised by tests via monkeypatch
    psutil = None

MB = 1024.0 * 1024.0
ENERGY_UNAVAILABLE = "UNAVAILABLE"
ENERGY_MEASURED = "MEASURED_EXTERNAL"
ENERGY_FAILED = "MEASUREMENT_FAILED"
ENERGY_NOTE = (
    "Energy was not measured. Latency, CPU use and memory are not energy, and no wattage is estimated."
)

STAGES = (
    "model_load", "detection", "embedding", "quality", "enhancement",
    "open_set", "conformal", "decision", "total",
)


class ResourcePolicyError(ValueError):
    """The resource policy is misconfigured."""


# =================================================================== energy
@dataclass
class EnergyReading:
    """Result of an energy measurement. joules is None unless a real meter supplied it."""

    status: str = ENERGY_UNAVAILABLE
    joules: Optional[float] = None
    method: Optional[str] = None
    note: str = ENERGY_NOTE


class EnergyMeter:
    """Interface for energy measurement. The default reports UNAVAILABLE.

    To plug in real hardware, subclass and implement start() and stop(), or use
    CumulativeEnergyMeter with a function that reads a cumulative energy counter in joules.
    """

    name = "none"

    def start(self) -> None:  # noqa: D401
        return None

    def stop(self) -> EnergyReading:
        return EnergyReading()


class CumulativeEnergyMeter(EnergyMeter):
    """Energy from a user-supplied cumulative counter (joules), read at start and stop.

    `read_joules` must return the meter's running total in joules (e.g. from an external power
    meter's API). Nothing in this project provides such a reader; it has to come from real
    hardware. Invalid readings give status MEASUREMENT_FAILED, never a guessed value.
    """

    def __init__(self, read_joules: Callable[[], float], method: str = "external meter") -> None:
        self._read = read_joules
        self.name = method
        self._start: Optional[float] = None

    def start(self) -> None:
        try:
            value = float(self._read())
            self._start = value if math.isfinite(value) else None
        except Exception as exc:
            logger.warning("Energy meter start failed: %s", exc)
            self._start = None

    def stop(self) -> EnergyReading:
        try:
            end = float(self._read())
        except Exception as exc:
            return EnergyReading(ENERGY_FAILED, None, self.name, f"Energy meter read failed: {exc}")
        if self._start is None or not math.isfinite(end) or end < self._start:
            return EnergyReading(ENERGY_FAILED, None, self.name, "Energy meter returned an invalid or decreasing value.")
        return EnergyReading(ENERGY_MEASURED, end - self._start, self.name,
                             "Measured by an external meter: covers the whole device, not only this program.")


# ============================================================ device & model
def device_info() -> Dict[str, Any]:
    """Execution environment: configured device, PyTorch/CUDA status, CPU cores, OS.

    Never assumes a GPU. Works without PyTorch or psutil (fields become None).
    """
    info: Dict[str, Any] = {
        "configured_device": config.RESOURCE.get("device"),
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count(),
        "physical_cpus": None,
        "total_memory_mb": None,
        "psutil_available": psutil is not None,
        "torch_version": None,
        "torch_num_threads": None,
        "cuda_available": False,
        "cuda_device_count": 0,
        "cuda_device_name": None,
        "effective_device": "cpu",
    }
    if psutil is not None:
        try:
            info["physical_cpus"] = psutil.cpu_count(logical=False)
            info["total_memory_mb"] = round(psutil.virtual_memory().total / MB, 1)
        except Exception as exc:
            logger.warning("psutil system info failed: %s", exc)
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["torch_num_threads"] = torch.get_num_threads()
        cuda = bool(torch.cuda.is_available())
        info["cuda_available"] = cuda
        if cuda:
            info["cuda_device_count"] = torch.cuda.device_count()
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
    except Exception as exc:  # torch missing or broken: report, do not crash
        info["torch_error"] = str(exc)
    configured = str(info["configured_device"] or "cpu")
    info["effective_device"] = configured if (configured.startswith("cuda") and info["cuda_available"]) else "cpu"
    if configured.startswith("cuda") and not info["cuda_available"]:
        info["warning"] = "CUDA was configured but is not available; the models would run on the CPU or fail to load."
    return info


def model_info(model: Any) -> Dict[str, Any]:
    """Parameter count, device and dtype of a PyTorch model. Fields are None if unavailable."""
    out: Dict[str, Any] = {"type": type(model).__name__, "parameter_count": None, "device": None, "dtype": None}
    params = getattr(model, "parameters", None)
    if not callable(params):
        return out
    try:
        plist = list(params())
        out["parameter_count"] = int(sum(int(p.numel()) for p in plist))
        if plist:
            out["device"] = str(plist[0].device)
            out["dtype"] = str(plist[0].dtype)
    except Exception as exc:
        out["error"] = str(exc)
    return out


# ============================================================ measurements
@dataclass
class StageMeasurement:
    """Resources used by one stage. Any field that could not be measured is None."""

    name: str
    latency_ms: Optional[float] = None
    process_cpu_seconds: Optional[float] = None
    process_cpu_percent: Optional[float] = None             # 100 = one core busy
    process_cpu_percent_of_machine: Optional[float] = None  # 0-100 of all logical cores
    cpu_reliable: bool = False
    system_cpu_percent: Optional[float] = None              # whole machine, all programs
    process_rss_mb: Optional[float] = None
    process_rss_delta_mb: Optional[float] = None
    process_peak_wset_mb: Optional[float] = None             # Windows only
    system_available_memory_mb: Optional[float] = None
    python_alloc_peak_mb: Optional[float] = None             # tracemalloc, Python heap only
    ok: bool = True                                          # False if the stage raised
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _finite_nonneg(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def sanitize(m: StageMeasurement) -> StageMeasurement:
    """Replace impossible values (negative, NaN, infinite) with None and record a warning."""
    for name in ("latency_ms", "process_cpu_seconds", "process_cpu_percent", "process_cpu_percent_of_machine",
                 "system_cpu_percent", "process_rss_mb", "process_peak_wset_mb",
                 "system_available_memory_mb", "python_alloc_peak_mb"):
        v = getattr(m, name)
        if v is not None and not _finite_nonneg(v):
            m.warnings.append(f"Invalid {name} value {v!r} was discarded.")
            setattr(m, name, None)
    if m.process_rss_delta_mb is not None and not (isinstance(m.process_rss_delta_mb, (int, float))
                                                   and math.isfinite(m.process_rss_delta_mb)):
        m.warnings.append("Invalid process_rss_delta_mb value was discarded.")
        m.process_rss_delta_mb = None
    if m.system_cpu_percent is not None and m.system_cpu_percent > 100.0 + 1e-6:
        m.warnings.append(f"System CPU {m.system_cpu_percent} % exceeds 100 % and was discarded.")
        m.system_cpu_percent = None
    if m.latency_ms is None:
        m.process_cpu_percent = m.process_cpu_percent_of_machine = None
        m.cpu_reliable = False
    return m


class ResourceMonitor:
    """Measures stages. Use `with monitor.stage("detection"): ...`.

    Args:
        track_python_allocations: enable tracemalloc per stage (slow; Python heap only).
        clock / cpu_clock: injectable for tests (default perf_counter / process_time).
        process: injectable psutil.Process-like object (tests). None -> real process if psutil exists.
    """

    def __init__(
        self,
        track_python_allocations: Optional[bool] = None,
        clock: Callable[[], float] = time.perf_counter,
        cpu_clock: Callable[[], float] = time.process_time,
        process: Any = None,
        cpu_reliable_min_ms: Optional[float] = None,
    ) -> None:
        pol = config.RESOURCE_POLICY
        self.track_python_allocations = (pol["track_python_allocations"] if track_python_allocations is None
                                         else bool(track_python_allocations))
        self.cpu_reliable_min_ms = pol["cpu_reliable_min_ms"] if cpu_reliable_min_ms is None else cpu_reliable_min_ms
        self._clock, self._cpu_clock = clock, cpu_clock
        self._logical_cpus = os.cpu_count() or 1
        self._process = process
        if self._process is None and psutil is not None:
            try:
                self._process = psutil.Process()
            except Exception as exc:
                logger.warning("psutil.Process() failed: %s", exc)
        self.measurements: List[StageMeasurement] = []

    @property
    def memory_available(self) -> bool:
        return self._process is not None

    def _rss(self) -> Tuple[Optional[float], Optional[float]]:
        if self._process is None:
            return None, None
        try:
            mem = self._process.memory_info()
            peak = getattr(mem, "peak_wset", None)
            return float(mem.rss) / MB, (float(peak) / MB if peak is not None else None)
        except Exception as exc:
            logger.warning("Process memory read failed: %s", exc)
            return None, None

    @staticmethod
    def _cpu_snapshot() -> Optional[Tuple[float, float]]:
        """(busy seconds, total seconds) summed over all CPUs. Each stage keeps its own snapshot,
        so nested stages do not disturb each other (psutil.cpu_percent keeps one global state)."""
        if psutil is None:
            return None
        try:
            t = psutil.cpu_times()
            total = float(sum(t))
            return total - float(t.idle), total
        except Exception:
            return None

    @staticmethod
    def _system_cpu_between(a: Optional[Tuple[float, float]], b: Optional[Tuple[float, float]]) -> Optional[float]:
        if a is None or b is None:
            return None
        d_total = b[1] - a[1]
        if d_total <= 0:
            return None  # interval shorter than the OS counter resolution
        return max(0.0, min(100.0, (b[0] - a[0]) / d_total * 100.0))

    @staticmethod
    def _available_mb() -> Optional[float]:
        if psutil is None:
            return None
        try:
            return float(psutil.virtual_memory().available) / MB
        except Exception:
            return None

    def process_memory_mb(self) -> Optional[float]:
        """Current resident memory of this process in MB (None without psutil)."""
        return self._rss()[0]

    @contextmanager
    def stage(self, name: str) -> Iterator[StageMeasurement]:
        """Measure the enclosed block. The measurement is appended even if the block raises."""
        m = StageMeasurement(name=name)
        rss_before, _ = self._rss()
        snap_before = self._cpu_snapshot()
        started_tracing = False
        if self.track_python_allocations:
            if not tracemalloc.is_tracing():
                tracemalloc.start()
                started_tracing = True
            tracemalloc.reset_peak()
        t0, c0 = self._clock(), self._cpu_clock()
        try:
            yield m
        except Exception:
            m.ok = False
            raise
        finally:
            t1, c1 = self._clock(), self._cpu_clock()
            wall = t1 - t0
            cpu = c1 - c0
            m.latency_ms = wall * 1000.0
            m.process_cpu_seconds = cpu
            if wall > 0:
                m.process_cpu_percent = cpu / wall * 100.0
                m.process_cpu_percent_of_machine = m.process_cpu_percent / self._logical_cpus
            m.cpu_reliable = m.latency_ms is not None and m.latency_ms >= self.cpu_reliable_min_ms
            if not m.cpu_reliable:
                m.warnings.append("Stage shorter than the CPU clock can resolve reliably; CPU percent is approximate.")
            m.system_cpu_percent = self._system_cpu_between(snap_before, self._cpu_snapshot())
            rss_after, peak = self._rss()
            m.process_rss_mb, m.process_peak_wset_mb = rss_after, peak
            if rss_after is not None and rss_before is not None:
                m.process_rss_delta_mb = rss_after - rss_before
            m.system_available_memory_mb = self._available_mb()
            if self.track_python_allocations and tracemalloc.is_tracing():
                m.python_alloc_peak_mb = tracemalloc.get_traced_memory()[1] / MB
                if started_tracing:
                    tracemalloc.stop()
            self.measurements.append(sanitize(m))

    def reset(self) -> None:
        self.measurements = []


# ================================================================ model cache
class ModelCache:
    """Loads FaceNet and MTCNN once, records the load time, and reuses them.

    Passing the cached objects to Step 2-9 functions avoids repeated model loading. The models
    are the same ones the other modules would load themselves.
    """

    def __init__(self, monitor: Optional[ResourceMonitor] = None,
                 model_loader: Optional[Callable[[], Any]] = None,
                 detector_loader: Optional[Callable[[], Any]] = None) -> None:
        self.monitor = monitor or ResourceMonitor()
        self._model_loader = model_loader
        self._detector_loader = detector_loader
        self._model = None
        self._detector = None
        self.load_records: Dict[str, Dict[str, Any]] = {}

    def _load(self, key: str, loader: Callable[[], Any]) -> Any:
        with self.monitor.stage(f"model_load:{key}") as m:
            obj = loader()
        info = model_info(obj) if key == "facenet" else {"type": type(obj).__name__}
        if key == "mtcnn":  # MTCNN holds three sub-networks
            info.update(model_info(obj))
        self.load_records[key] = {"load_ms": m.latency_ms, **info}
        return obj

    @property
    def model(self):
        if self._model is None:
            if self._model_loader is None:
                from modules.face_recognition import load_model

                self._model_loader = load_model
            self._model = self._load("facenet", self._model_loader)
        return self._model

    @property
    def detector(self):
        if self._detector is None:
            if self._detector_loader is None:
                from modules.face_detection import create_detector

                self._detector_loader = create_detector
            self._detector = self._load("mtcnn", self._detector_loader)
        return self._detector

    @property
    def loads(self) -> int:
        return len(self.load_records)


# ================================================================== policy
@dataclass
class ResourcePolicy:
    mode: str
    max_frame_ms: Optional[float]
    max_session_ms: Optional[float]
    max_process_memory_mb: Optional[float]
    max_frames: Optional[int]
    enhancement_only_when_requested: bool
    track_python_allocations: bool
    cpu_reliable_min_ms: float

    @classmethod
    def from_config(cls, overrides: Optional[Dict[str, Any]] = None) -> "ResourcePolicy":
        values = dict(config.RESOURCE_POLICY)
        if overrides:
            values.update(overrides)
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ResourcePolicyError(f"Unknown resource policy setting(s): {sorted(unknown)}")
        try:
            p = cls(**values)
        except TypeError as exc:
            raise ResourcePolicyError(f"Resource policy is incomplete: {exc}") from exc
        p.validate()
        return p

    def validate(self) -> None:
        if self.mode not in ("warn", "enforce"):
            raise ResourcePolicyError("mode must be 'warn' or 'enforce'.")
        for name in ("max_frame_ms", "max_session_ms", "max_process_memory_mb"):
            v = getattr(self, name)
            if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0):
                raise ResourcePolicyError(f"{name} must be a positive number or None, got {v!r}.")
        if self.max_frames is not None and (isinstance(self.max_frames, bool) or not isinstance(self.max_frames, int)
                                            or self.max_frames < 1):
            raise ResourcePolicyError("max_frames must be an integer >= 1 or None.")
        for name in ("enhancement_only_when_requested", "track_python_allocations"):
            if not isinstance(getattr(self, name), bool):
                raise ResourcePolicyError(f"{name} must be True or False.")
        if not _finite_nonneg(self.cpu_reliable_min_ms):
            raise ResourcePolicyError("cpu_reliable_min_ms must be a non-negative number.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BudgetStatus:
    """Result of a budget check. `allow_more_work` is False only in enforce mode."""

    within_budget: bool = True
    allow_more_work: bool = True
    warnings: List[str] = field(default_factory=list)
    changes: List[str] = field(default_factory=list)  # behaviour changes made because of the policy


def check_budget(
    policy: ResourcePolicy,
    frame_ms: Optional[float] = None,
    session_ms: Optional[float] = None,
    process_memory_mb: Optional[float] = None,
    frames_processed: Optional[int] = None,
) -> BudgetStatus:
    """Compare measured values with the budget. Missing or invalid measurements are reported, not guessed."""
    status = BudgetStatus()
    checks = [
        ("frame time", frame_ms, policy.max_frame_ms, "ms"),
        ("session time", session_ms, policy.max_session_ms, "ms"),
        ("process memory", process_memory_mb, policy.max_process_memory_mb, "MB"),
    ]
    for label, value, limit, unit in checks:
        if limit is None:
            continue
        if value is None:
            status.warnings.append(f"{label} was not measured, so its budget could not be checked.")
            continue
        if not _finite_nonneg(value):
            status.warnings.append(f"{label} measurement {value!r} is invalid, so its budget could not be checked.")
            continue
        if value > limit:
            status.within_budget = False
            status.warnings.append(f"{label} {value:.1f} {unit} exceeds the budget of {limit:.1f} {unit}.")
    if policy.max_frames is not None and frames_processed is not None and frames_processed >= policy.max_frames:
        status.within_budget = False
        status.warnings.append(f"Frame cap of {policy.max_frames} reached.")
    if not status.within_budget and policy.mode == "enforce":
        status.allow_more_work = False
        status.changes.append(
            "Resource policy (enforce): no further frames or enhancement will be requested. Recognition thresholds "
            "and calibration are unchanged, but fewer frames may make the outcome less reliable."
        )
    return status


# ============================================================ pipeline record
@dataclass
class PipelineMeasurement:
    """Measurements for one monitored frame or session (no images, no labels)."""

    kind: str = "frame"
    device: Dict[str, Any] = field(default_factory=dict)
    stages: List[StageMeasurement] = field(default_factory=list)
    total_ms: Optional[float] = None
    energy: EnergyReading = field(default_factory=EnergyReading)
    budget: BudgetStatus = field(default_factory=BudgetStatus)
    models: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    input_kind: str = "unspecified"   # e.g. "real image", "synthetic"
    notes: List[str] = field(default_factory=list)

    def stage(self, name: str) -> Optional[StageMeasurement]:
        return next((s for s in self.stages if s.name == name), None)

    def to_log_record(self, timestamp: str) -> Dict[str, Any]:
        last = self.stages[-1] if self.stages else None
        return {
            "timestamp": timestamp,
            "kind": self.kind,
            "input_kind": self.input_kind,
            "device": self.device.get("effective_device"),
            "torch_num_threads": self.device.get("torch_num_threads"),
            "cuda_available": self.device.get("cuda_available"),
            "stages": [
                {k: v for k, v in s.to_dict().items() if k in (
                    "name", "latency_ms", "process_cpu_percent", "process_cpu_percent_of_machine", "cpu_reliable",
                    "system_cpu_percent", "process_rss_mb", "process_rss_delta_mb", "python_alloc_peak_mb", "ok")}
                for s in self.stages
            ],
            "total_pipeline_ms": self.total_ms,
            "process_rss_mb": last.process_rss_mb if last else None,
            "energy_status": self.energy.status,
            "energy_joules": self.energy.joules,
            "energy_method": self.energy.method,
            "within_budget": self.budget.within_budget,
            "budget_warnings": self.budget.warnings,
            "policy_changes": self.budget.changes,
            "models": {k: {kk: vv for kk, vv in v.items() if kk in ("load_ms", "parameter_count", "device", "dtype")}
                       for k, v in self.models.items()},
            "notes": self.notes,
        }


class ResourceLogger:
    """Append-only local JSON-lines log of resource measurements."""

    def __init__(self, path: Optional[Path] = None, clock: Optional[Callable[[], datetime]] = None) -> None:
        self.path = Path(path or config.RESOURCE_LOG_FILE)
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def log(self, pm: PipelineMeasurement) -> bool:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(pm.to_log_record(self._clock().isoformat()), sort_keys=True, allow_nan=False)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            return True
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("Resource log write failed: %s", exc)
            return False

    def read_all(self) -> List[Dict[str, Any]]:
        if not self.path.is_file():
            return []
        rows = []
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
        return rows


# ======================================================== monitored pipeline
class MonitoredPipeline:
    """Runs Steps 2-8 for one frame with timing around every stage.

    The stage order and the functions called are exactly those of extract_embeddings (Step 3),
    recognize_embedding (Step 6), CalibrationSet.evaluate_embedding (Step 7) and decide (Step 8).
    Only one face per frame is processed, matching Step 9's frame_from_image.
    """

    def __init__(
        self,
        calibration,
        enrollment,
        cache: Optional[ModelCache] = None,
        policy: Optional[ResourcePolicy] = None,
        decision_policy=None,
        energy_meter: Optional[EnergyMeter] = None,
        resource_logger: Optional[ResourceLogger] = None,
        monitor: Optional[ResourceMonitor] = None,
        conformal_mode: str = "pooled",
    ) -> None:
        self.policy = policy or ResourcePolicy.from_config()
        self.monitor = monitor or ResourceMonitor(self.policy.track_python_allocations,
                                                  cpu_reliable_min_ms=self.policy.cpu_reliable_min_ms)
        self.cache = cache or ModelCache(self.monitor)
        self.cache.monitor = self.monitor
        self.calibration, self.enrollment = calibration, enrollment
        self.decision_policy = decision_policy
        self.energy_meter = energy_meter or EnergyMeter()
        self.resource_logger = resource_logger
        self.conformal_mode = conformal_mode
        self._device = device_info()

    def process_frame(self, image, source_id: Optional[str] = None, input_kind: str = "unspecified",
                      session_ms: Optional[float] = None, frames_processed: Optional[int] = None):
        """Process one image. Returns (FrameInput, DecisionResult or None, PipelineMeasurement)."""
        from modules.decision_engine import DecisionInput, decide
        from modules.face_detection import detect_faces, load_image
        from modules.face_recognition import crop_face, embed_crops
        from modules.image_quality import assess_image_quality, crop_face_region
        from modules.open_set_recognition import recognize_embedding
        from modules.sequential_evidence import FrameInput

        mon = self.monitor
        mon.reset()
        pm = PipelineMeasurement(kind="frame", device=self._device, input_kind=input_kind)
        # Models are loaded before the timed frame so a first-time load does not inflate the frame time.
        detector, model = self.cache.detector, self.cache.model
        pm.models = dict(self.cache.load_records)
        load_stages = [m for m in mon.measurements if m.name.startswith("model_load")]
        mon.reset()

        self.energy_meter.start()
        frame = FrameInput(source_id=source_id)
        decision = None
        with mon.stage("total"):
            try:
                with mon.stage("detection"):
                    det = detect_faces(image, detector=detector)
                if not det.ok or det.num_faces != 1:
                    frame.error = det.error if not det.ok else (
                        "No face detected in the image." if det.num_faces == 0
                        else f"{det.num_faces} faces found; exactly one is required")
                else:
                    with mon.stage("embedding"):
                        pil = load_image(image)
                        crops = np.stack([crop_face(pil, f) for f in det.faces])
                        vec = embed_crops(crops, model=model)[0]
                    with mon.stage("quality"):
                        crop = crop_face_region(pil, det.faces[0])
                        quality = assess_image_quality(crop, color_order="RGB") if crop is not None else None
                    category = quality.category if quality is not None and quality.ok else None
                    with mon.stage("open_set"):
                        open_set = recognize_embedding(vec, enrollment=self.enrollment, quality_category=category)
                    with mon.stage("conformal"):
                        conformal = self.calibration.evaluate_embedding(vec, self.enrollment, self.conformal_mode, category)
                    frame = FrameInput(open_set=open_set, conformal=conformal, quality=quality, source_id=source_id)
                    with mon.stage("decision"):
                        decision = decide(DecisionInput(open_set=open_set, conformal=conformal, quality=quality),
                                          self.decision_policy)
            except Exception as exc:  # report the failure; never hide it as a result
                frame = FrameInput(error=f"Pipeline failed: {exc}", source_id=source_id)
                pm.notes.append(f"Pipeline raised {type(exc).__name__}: {exc}")
        pm.energy = self.energy_meter.stop()

        stages = list(mon.measurements)
        total = next(m for m in stages if m.name == "total")
        pm.stages = load_stages + [m for m in stages if m.name != "total"] + [total]
        pm.total_ms = total.latency_ms
        pm.budget = check_budget(self.policy, frame_ms=pm.total_ms, session_ms=session_ms,
                                 process_memory_mb=total.process_rss_mb, frames_processed=frames_processed)
        if load_stages:
            pm.notes.append("Model loading happened in this call and is reported separately from total_pipeline_ms.")
        if self.resource_logger is not None:
            self.resource_logger.log(pm)
        return frame, decision, pm

    def measure_enhancement(self, crop: np.ndarray, quality=None) -> Tuple[Any, StageMeasurement]:
        """Time Step 5 enhancement on one crop. Use only when the decision engine asks for it
        (policy enhancement_only_when_requested). Returns (EnhancementResult, measurement)."""
        from modules.image_enhancement import enhance_adaptive

        self.monitor.reset()
        with self.monitor.stage("enhancement") as m:
            result = enhance_adaptive(crop, quality=quality, color_order="RGB")
        return result, m


def run_monitored_session(
    images: Iterable[Any],
    pipeline: MonitoredPipeline,
    manager=None,
    clock: Callable[[], float] = time.perf_counter,
) -> Tuple[Any, PipelineMeasurement, List[PipelineMeasurement]]:
    """Feed images to a Step 9 session one at a time, measuring every frame.

    The session's own logic decides when to stop. The resource policy can only stop it EARLIER
    (enforce mode), and when it does, the reason is recorded and the session ends without a
    final identity claim (stop reason INPUT_EXHAUSTED, last action unchanged).

    Returns:
        (manager, session PipelineMeasurement, list of per-frame PipelineMeasurements).
    """
    from modules.sequential_evidence import SequentialEvidenceManager

    mgr = manager or SequentialEvidenceManager()
    session = PipelineMeasurement(kind="session", device=pipeline._device)
    frames: List[PipelineMeasurement] = []
    cap = pipeline.policy.max_frames
    if cap is not None and cap < mgr.settings.max_frames:
        session.budget.changes.append(
            f"Resource policy caps the session at {cap} frame(s) instead of {mgr.settings.max_frames}. "
            "Thresholds and calibration are unchanged.")
    start = clock()
    pipeline.energy_meter.start()
    for n, image in enumerate(images):
        elapsed = (clock() - start) * 1000.0
        frame, _, pm = pipeline.process_frame(image, source_id=f"frame_{n}", session_ms=elapsed,
                                              frames_processed=mgr.frames_processed)
        frames.append(pm)
        outcome = mgr.add_frame(frame)
        if outcome.finished:
            break
        status = check_budget(pipeline.policy, frame_ms=pm.total_ms, session_ms=(clock() - start) * 1000.0,
                              process_memory_mb=pm.stage("total").process_rss_mb if pm.stage("total") else None,
                              frames_processed=mgr.frames_processed)
        session.budget.warnings.extend(w for w in status.warnings if w not in session.budget.warnings)
        if not status.within_budget:
            session.budget.within_budget = False
        if not status.allow_more_work:
            session.budget.allow_more_work = False
            session.budget.changes.extend(c for c in status.changes if c not in session.budget.changes)
            session.notes.append("Session stopped early by the resource policy; no final identity claim was made.")
            break
    if not mgr.finished:
        mgr.run([])
    session.energy = pipeline.energy_meter.stop()
    session.total_ms = (clock() - start) * 1000.0
    session.stages = [StageMeasurement(name="session_total", latency_ms=session.total_ms, cpu_reliable=False)]
    if pipeline.resource_logger is not None:
        pipeline.resource_logger.log(session)
    return mgr, session, frames


# ================================================================ CLI helpers
def _summarise(name: str, values: List[float]) -> str:
    vals = [v for v in values if v is not None]
    if not vals:
        return f"  {name:<22} n/a"
    if len(vals) == 1:
        return f"  {name:<22} {vals[0]:9.1f} ms"
    return (f"  {name:<22} median {statistics.median(vals):8.1f} ms   "
            f"min {min(vals):8.1f}   max {max(vals):8.1f}   (n={len(vals)})")


def _synthetic_demo(repeats: int, use_log: bool) -> None:
    """Real CPU timings of every stage on SYNTHETIC inputs (not a face benchmark)."""
    from modules.conformal_calibration import CalibrationInput, build_calibration_set
    from modules.decision_engine import DecisionInput, decide
    from modules.face_detection import detect_faces
    from modules.face_recognition import EMBEDDING_DIM, EnrollmentDB, embed_crops
    from modules.image_enhancement import enhance_adaptive
    from modules.image_quality import assess_image_quality
    from modules.open_set_recognition import recognize_embedding

    print("SYNTHETIC DEMO: real timings on this computer, but the inputs are generated noise images and")
    print("random vectors, NOT faces. The numbers show the cost of each stage, not recognition performance.\n")
    dev = device_info()
    print(f"Device: {dev['effective_device']}  torch {dev['torch_version']}  threads {dev['torch_num_threads']}  "
          f"CUDA available: {dev['cuda_available']}  logical CPUs {dev['logical_cpus']}  "
          f"physical CPUs {dev['physical_cpus']}  RAM {dev['total_memory_mb']} MB  ({dev['os']})")

    mon = ResourceMonitor()
    cache = ModelCache(mon)
    _ = cache.detector, cache.model
    for key, rec in cache.load_records.items():
        print(f"Model {key}: load {rec['load_ms']:.1f} ms, {rec['parameter_count']} parameters, "
              f"device {rec['device']}, dtype {rec['dtype']}")
    print(f"Models loaded {cache.loads} time(s); reused for every repeat below.\n")

    rng = np.random.default_rng(config.CONFORMAL["random_seed"])
    image = np.clip(rng.normal(128, 50, (480, 640, 3)), 0, 255).astype(np.uint8)
    crop_u8 = np.clip(rng.normal(70, 30, (160, 160, 3)), 0, 255).astype(np.uint8)
    crops = rng.uniform(-1, 1, (1, 3, 160, 160)).astype(np.float32)

    def unit(i):
        v = np.zeros(EMBEDDING_DIM, np.float32)
        v[i] = 1
        return v

    gallery = EnrollmentDB(np.stack([unit(i) for i in range(20)]), [f"synthetic_{i}" for i in range(20)], "vggface2")
    cal = build_calibration_set(
        [CalibrationInput(f"c{i}", f"synthetic_stranger_{i}", rng.normal(size=EMBEDDING_DIM).astype(np.float32), "GOOD")
         for i in range(200)], gallery).calibration_set

    times: Dict[str, List[float]] = {k: [] for k in ("detection", "embedding", "quality", "enhancement",
                                                      "open_set", "conformal", "decision", "total")}
    rss = []
    for _ in range(repeats):
        mon.reset()
        with mon.stage("total"):
            with mon.stage("detection"):
                detect_faces(image, detector=cache.detector)
            with mon.stage("embedding"):
                vec = embed_crops(crops, model=cache.model)[0]
            with mon.stage("quality"):
                q = assess_image_quality(crop_u8)
            with mon.stage("enhancement"):
                enhance_adaptive(crop_u8, quality=q)
            with mon.stage("open_set"):
                os_res = recognize_embedding(vec, enrollment=gallery)
            with mon.stage("conformal"):
                cf_res = cal.evaluate_embedding(vec, gallery)
            with mon.stage("decision"):
                decide(DecisionInput(open_set=os_res, conformal=cf_res, quality=q))
        for m in mon.measurements:
            times[m.name].append(m.latency_ms)
        tot = next(m for m in mon.measurements if m.name == "total")
        rss.append(tot.process_rss_mb)
        if use_log:
            pm = PipelineMeasurement(kind="synthetic_demo", device=dev, stages=list(mon.measurements),
                                     total_ms=tot.latency_ms, input_kind="synthetic", models=cache.load_records,
                                     budget=check_budget(ResourcePolicy.from_config(), tot.latency_ms, None,
                                                         tot.process_rss_mb))
            ResourceLogger().log(pm)

    print(f"Stage latency over {repeats} repeat(s) (enhancement is always run here only to time it):")
    for name, vals in times.items():
        print(_summarise(name, vals))
    tot = next(m for m in mon.measurements if m.name == "total")
    sys_cpu = "n/a" if tot.system_cpu_percent is None else f"{tot.system_cpu_percent:.0f} %"
    print(f"\nLast repeat: process CPU {tot.process_cpu_percent:.0f} % of one core "
          f"({tot.process_cpu_percent_of_machine:.0f} % of the machine), system CPU {sys_cpu} (all programs), "
          f"process memory {tot.process_rss_mb:.0f} MB, available RAM {tot.system_available_memory_mb:.0f} MB")
    print(f"Energy: {ENERGY_UNAVAILABLE}. {ENERGY_NOTE}")
    if use_log:
        print(f"Logged {repeats} record(s) to {config.RESOURCE_LOG_FILE}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Edge resource monitoring (local, CPU).")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("device", help="Show device information")
    sub.add_parser("policy", help="Show the resource policy")
    p_demo = sub.add_parser("demo", help="Time every stage on synthetic inputs (no face data needed)")
    p_demo.add_argument("--repeats", type=int, default=3)
    p_demo.add_argument("--no-log", action="store_true")
    p_prof = sub.add_parser("profile", help="Run a monitored session on real images (needs enrollment + calibration)")
    p_prof.add_argument("images", nargs="+")
    p_prof.add_argument("--no-log", action="store_true")
    sub.add_parser("log", help="Show stored resource measurements")
    args = parser.parse_args()

    if args.command == "device":
        for k, v in device_info().items():
            print(f"  {k}: {v}")
    elif args.command == "policy":
        for k, v in ResourcePolicy.from_config().to_dict().items():
            print(f"  {k}: {v}   [{config.RESOURCE_POLICY_STATUS.get(k)}]")
    elif args.command == "demo":
        _synthetic_demo(max(1, args.repeats), not args.no_log)
    elif args.command == "log":
        rows = ResourceLogger().read_all()
        print(f"{len(rows)} record(s)")
        for r in rows[-20:]:
            print(f"  {r['timestamp']}  {r['kind']:<15} {r['input_kind']:<10} total={r['total_pipeline_ms']} ms  "
                  f"energy={r['energy_status']}  within_budget={r['within_budget']}")
    else:
        from modules.conformal_calibration import CalibrationError, load_calibration
        from modules.face_recognition import EnrollmentError, load_enrollment

        try:
            pipe = MonitoredPipeline(load_calibration(), load_enrollment(),
                                     resource_logger=None if args.no_log else ResourceLogger())
        except (CalibrationError, EnrollmentError) as exc:
            print(f"Error: {exc}")
        else:
            mgr, session, frames = run_monitored_session(args.images, pipe)
            for n, pm in enumerate(frames, 1):
                parts = ", ".join(f"{s.name} {s.latency_ms:.1f}" for s in pm.stages if s.latency_ms is not None)
                print(f"Frame {n}: {parts} (ms)")
                for w in pm.budget.warnings:
                    print(f"   Warning: {w}")
            print(f"Session: {session.total_ms:.1f} ms, final action {mgr.last_decision.action if mgr.last_decision else None}, "
                  f"stop reason {mgr.stop_reason}; energy {session.energy.status}")
            for c in session.budget.changes:
                print(f"   Policy change: {c}")
