"""Tests for modules/resource_monitor.py.

Test kinds:
  [MOCKED]   Fake clocks, fake process/psutil objects, fake models. Exact numbers come from the
             mocks, so these check the arithmetic and the handling logic only.
  [REAL]     Actual measurements on this laptop (real clocks, real psutil, real CPU work).
             They only check that the values are present and plausible (e.g. positive), never
             a specific speed, because timings vary from run to run and machine to machine.
  [REAL MODEL] Load the real MTCNN / FaceNet weights (skipped if unavailable).

No test claims anything about energy: energy is always UNAVAILABLE unless a meter is mocked.
Files are written only to pytest temp folders.
"""
import json
import math
import time
import tracemalloc
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

import config
from modules import resource_monitor as rm
from modules.resource_monitor import (
    ENERGY_FAILED,
    ENERGY_MEASURED,
    ENERGY_UNAVAILABLE,
    BudgetStatus,
    CumulativeEnergyMeter,
    EnergyMeter,
    ModelCache,
    MonitoredPipeline,
    PipelineMeasurement,
    ResourceLogger,
    ResourceMonitor,
    ResourcePolicy,
    ResourcePolicyError,
    StageMeasurement,
    check_budget,
    device_info,
    model_info,
    run_monitored_session,
    sanitize,
)


# ---------------------------------------------------------------- helpers
class FakeClock:
    """Returns preset values in order (seconds)."""

    def __init__(self, *values):
        self.values = list(values)

    def __call__(self):
        return self.values.pop(0)


class FakeProcess:
    def __init__(self, rss_values, peak=None):
        self.rss = list(rss_values)
        self.peak = peak

    def memory_info(self):
        info = SimpleNamespace(rss=self.rss.pop(0))
        if self.peak is not None:
            info.peak_wset = self.peak
        return info


def busy(seconds=0.15):
    end = time.perf_counter() + seconds
    x = 0
    while time.perf_counter() < end:
        x += 1
    return x


# ===================================================== 1. latency [MOCKED + REAL]
def test_latency_uses_the_wall_clock_mocked():
    mon = ResourceMonitor(clock=FakeClock(10.0, 10.25), cpu_clock=FakeClock(1.0, 1.1), process=None)
    with mon.stage("detection") as m:
        pass
    assert m.latency_ms == pytest.approx(250.0) and m.name == "detection" and m.ok
    assert mon.measurements == [m]


def test_latency_is_real_and_positive_on_this_laptop():
    mon = ResourceMonitor()
    with mon.stage("sleep") as m:
        time.sleep(0.05)
    assert m.latency_ms >= 45  # sleep resolution on Windows can be coarse, so only a lower bound


def test_nested_stages_each_get_their_own_measurement():
    mon = ResourceMonitor()
    with mon.stage("total"):
        with mon.stage("a"):
            busy(0.02)
        with mon.stage("b"):
            busy(0.02)
    names = [m.name for m in mon.measurements]
    assert names == ["a", "b", "total"]
    a, b, total = mon.measurements
    assert total.latency_ms >= a.latency_ms + b.latency_ms - 1e-6


def test_measurement_is_kept_when_the_stage_raises():
    mon = ResourceMonitor()
    with pytest.raises(RuntimeError):
        with mon.stage("broken"):
            raise RuntimeError("boom")
    assert mon.measurements[0].name == "broken" and not mon.measurements[0].ok
    assert mon.measurements[0].latency_ms is not None


# =============================================================== 2. CPU interface
def test_process_cpu_percent_arithmetic_mocked(monkeypatch):
    monkeypatch.setattr(rm.os, "cpu_count", lambda: 4)
    mon = ResourceMonitor(clock=FakeClock(0.0, 0.5), cpu_clock=FakeClock(2.0, 2.75), process=None)
    with mon.stage("embedding") as m:
        pass
    assert m.process_cpu_seconds == pytest.approx(0.75)
    assert m.process_cpu_percent == pytest.approx(150.0)  # 1.5 cores busy
    assert m.process_cpu_percent_of_machine == pytest.approx(37.5)
    assert m.cpu_reliable is True


def test_short_stage_is_flagged_cpu_unreliable_mocked():
    mon = ResourceMonitor(clock=FakeClock(0.0, 0.01), cpu_clock=FakeClock(0.0, 0.0156), process=None)
    with mon.stage("quality") as m:
        pass
    assert m.cpu_reliable is False and any("CPU clock" in w for w in m.warnings)


def test_system_cpu_from_cpu_time_snapshots_mocked(monkeypatch):
    snaps = iter([SimpleNamespace(user=10.0, system=5.0, idle=85.0), SimpleNamespace(user=13.0, system=6.0, idle=91.0)])

    class FakeTimes:
        def __init__(self, ns):
            self.ns = ns

        def __iter__(self):
            return iter((self.ns.user, self.ns.system, self.ns.idle))

        @property
        def idle(self):
            return self.ns.idle

    monkeypatch.setattr(rm, "psutil", SimpleNamespace(cpu_times=lambda: FakeTimes(next(snaps)),
                                                      virtual_memory=lambda: SimpleNamespace(available=0, total=0)))
    mon = ResourceMonitor(clock=FakeClock(0, 1), cpu_clock=FakeClock(0, 0.5), process=None)
    with mon.stage("x") as m:
        pass
    # busy went 15 -> 19 (+4), total 100 -> 110 (+10): 40 % of the machine
    assert m.system_cpu_percent == pytest.approx(40.0)


def test_real_cpu_work_is_visible_on_this_laptop():
    mon = ResourceMonitor()
    with mon.stage("busy") as m:
        busy(0.2)
    assert m.cpu_reliable and m.process_cpu_percent > 30  # a busy loop keeps one core occupied
    assert m.process_cpu_percent_of_machine <= m.process_cpu_percent
    assert m.system_cpu_percent is None or 0 <= m.system_cpu_percent <= 100


def test_nested_stages_do_not_corrupt_each_others_system_cpu():
    mon = ResourceMonitor()
    with mon.stage("outer"):
        busy(0.15)
        with mon.stage("inner"):
            busy(0.15)
    outer = mon.measurements[-1]
    assert outer.name == "outer" and outer.system_cpu_percent is not None and outer.system_cpu_percent > 0


# ============================================================== 3. memory
def test_process_memory_and_delta_mocked():
    mb = rm.MB
    mon = ResourceMonitor(clock=FakeClock(0, 1), cpu_clock=FakeClock(0, 0.1),
                          process=FakeProcess([100 * mb, 130 * mb], peak=150 * mb))
    with mon.stage("model_load") as m:
        pass
    assert m.process_rss_mb == pytest.approx(130) and m.process_rss_delta_mb == pytest.approx(30)
    assert m.process_peak_wset_mb == pytest.approx(150)


def test_real_process_memory_is_reported_on_this_laptop():
    mon = ResourceMonitor()
    assert mon.memory_available
    rss = mon.process_memory_mb()
    assert rss is not None and rss > 10  # a Python process with torch loaded uses well over 10 MB
    with mon.stage("alloc") as m:
        block = np.ones((2000, 2000))  # about 30 MB
        block.sum()
    assert m.process_rss_mb > 0 and m.system_available_memory_mb > 0


def test_python_allocation_tracking_is_separate_and_optional():
    mon = ResourceMonitor(track_python_allocations=True)
    with mon.stage("lists") as m:
        data = [list(range(1000)) for _ in range(200)]
    assert m.python_alloc_peak_mb is not None and m.python_alloc_peak_mb > 1
    assert not tracemalloc.is_tracing()  # the monitor stops tracing it started
    off = ResourceMonitor(track_python_allocations=False)
    with off.stage("lists") as m2:
        data = [0] * 10
    assert m2.python_alloc_peak_mb is None


def test_python_allocations_do_not_see_pytorch_tensors():
    """[REAL] Shows why tracemalloc must not be read as process memory: NumPy is traced, PyTorch is not."""
    mon = ResourceMonitor(track_python_allocations=True)
    with mon.stage("numpy") as m_np:
        arr = np.ones((3000, 3000))  # about 69 MB
    del arr
    with mon.stage("torch") as m_t:
        ten = torch.ones(3000, 3000, dtype=torch.float64)  # also about 69 MB
    del ten
    assert m_np.python_alloc_peak_mb > 50
    assert m_t.python_alloc_peak_mb < 5  # the tensor memory is invisible to tracemalloc
    assert "NOT process memory" in rm.__doc__


# ===================================================== 4. device info [REAL]
def test_device_info_on_this_laptop_is_cpu_only():
    info = device_info()
    assert info["configured_device"] == "cpu" and info["effective_device"] == "cpu"
    assert info["torch_version"] and info["torch_num_threads"] >= 1
    assert isinstance(info["cuda_available"], bool)
    assert info["logical_cpus"] >= 1 and info["psutil_available"] is True
    assert "Windows" in info["os"] or info["os"]


def test_cuda_configured_but_missing_is_reported_not_assumed(monkeypatch):
    monkeypatch.setitem(config.RESOURCE, "device", "cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    info = device_info()
    assert info["effective_device"] == "cpu" and "not available" in info["warning"]


def test_cuda_details_are_read_when_present_mocked(monkeypatch):
    monkeypatch.setitem(config.RESOURCE, "device", "cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "Mock GPU")
    info = device_info()
    assert info["effective_device"] == "cuda" and info["cuda_device_name"] == "Mock GPU"


# ============================================================ 5. model info
def test_model_info_counts_parameters():
    net = torch.nn.Sequential(torch.nn.Linear(10, 5), torch.nn.Linear(5, 2))
    info = model_info(net)
    assert info["parameter_count"] == 10 * 5 + 5 + 5 * 2 + 2
    assert info["device"] == "cpu" and info["dtype"] == "torch.float32"


def test_model_info_without_parameters_gives_none():
    info = model_info(object())
    assert info["parameter_count"] is None and info["device"] is None


def test_model_cache_loads_once_and_reuses_mocked():
    calls = []

    def loader():
        calls.append(1)
        return torch.nn.Linear(4, 4)

    cache = ModelCache(model_loader=loader, detector_loader=lambda: torch.nn.Linear(2, 2))
    a, b = cache.model, cache.model
    assert a is b and calls == [1] and cache.loads == 1
    _ = cache.detector
    rec = cache.load_records["facenet"]
    assert rec["parameter_count"] == 20 and rec["load_ms"] is not None and cache.loads == 2


@pytest.fixture(scope="module")
def real_cache():
    from modules.face_recognition import ModelLoadError

    cache = ModelCache()
    try:
        _ = cache.detector, cache.model
    except ModelLoadError as exc:
        pytest.skip(f"Real weights unavailable: {exc}")
    return cache


def test_real_models_report_load_time_and_parameters(real_cache):
    """[REAL MODEL] Parameter counts are fixed properties of the architectures; times are only checked > 0."""
    fn, mt = real_cache.load_records["facenet"], real_cache.load_records["mtcnn"]
    assert fn["load_ms"] > 0 and mt["load_ms"] > 0
    assert fn["parameter_count"] > 1_000_000 and mt["parameter_count"] > 10_000
    assert fn["device"] == "cpu"


# ============================================================ 6. budget warnings
def test_budget_within_limits():
    status = check_budget(ResourcePolicy.from_config(), frame_ms=100, session_ms=500, process_memory_mb=300)
    assert status.within_budget and status.allow_more_work and status.warnings == [] and status.changes == []


def test_budget_overrun_warns_but_does_not_restrict_in_warn_mode():
    pol = ResourcePolicy.from_config({"max_frame_ms": 50.0})
    status = check_budget(pol, frame_ms=120.0)
    assert not status.within_budget and status.allow_more_work
    assert "exceeds the budget" in status.warnings[0] and status.changes == []


def test_budget_overrun_in_enforce_mode_restricts_and_records_the_change():
    pol = ResourcePolicy.from_config({"mode": "enforce", "max_process_memory_mb": 100.0})
    status = check_budget(pol, process_memory_mb=150.0)
    assert not status.allow_more_work
    assert "thresholds and calibration are unchanged" in status.changes[0]
    assert "less reliable" in status.changes[0]


def test_budget_frame_cap_and_no_limits():
    pol = ResourcePolicy.from_config({"max_frames": 2})
    assert not check_budget(pol, frames_processed=2).within_budget
    none = ResourcePolicy.from_config({"max_frame_ms": None, "max_session_ms": None, "max_process_memory_mb": None})
    assert check_budget(none, frame_ms=1e9, session_ms=1e9, process_memory_mb=1e9).within_budget


def test_budget_never_alters_recognition_settings():
    before = (dict(config.OPEN_SET), dict(config.DECISION_POLICY), dict(config.CONFORMAL), dict(config.SEQUENTIAL))
    check_budget(ResourcePolicy.from_config({"mode": "enforce", "max_frame_ms": 1.0}), frame_ms=999)
    assert (dict(config.OPEN_SET), dict(config.DECISION_POLICY), dict(config.CONFORMAL), dict(config.SEQUENTIAL)) == before


@pytest.mark.parametrize(
    "bad",
    [{"mode": "fast"}, {"max_frame_ms": 0}, {"max_frame_ms": -5}, {"max_session_ms": float("nan")},
     {"max_frames": 0}, {"max_frames": 1.5}, {"track_python_allocations": "yes"}, {"cpu_reliable_min_ms": -1},
     {"unknown_key": 1}],
)
def test_invalid_resource_policies_are_refused(bad):
    with pytest.raises(ResourcePolicyError):
        ResourcePolicy.from_config(bad)


def test_every_policy_setting_is_documented_as_provisional():
    assert set(config.RESOURCE_POLICY) == set(config.RESOURCE_POLICY_STATUS)
    assert all(v == "PROVISIONAL" for v in config.RESOURCE_POLICY_STATUS.values())


# =========================================== 7. missing optional dependencies [MOCKED]
def test_works_without_psutil(monkeypatch):
    monkeypatch.setattr(rm, "psutil", None)
    mon = ResourceMonitor()  # no process object can be created
    with mon.stage("x") as m:
        busy(0.11)
    assert m.latency_ms > 0 and m.process_cpu_percent is not None  # stdlib clocks still work
    assert m.process_rss_mb is None and m.system_cpu_percent is None and m.system_available_memory_mb is None
    assert not mon.memory_available
    info = device_info()
    assert info["psutil_available"] is False and info["physical_cpus"] is None and info["total_memory_mb"] is None
    status = check_budget(ResourcePolicy.from_config(), process_memory_mb=m.process_rss_mb)
    assert any("not measured" in w for w in status.warnings) and status.within_budget


def test_device_info_survives_a_broken_torch(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "torch":
            raise ImportError("torch missing")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    info = device_info()
    assert info["torch_version"] is None and "torch missing" in info["torch_error"] and info["effective_device"] == "cpu"


def test_psutil_errors_are_tolerated(monkeypatch):
    class Broken:
        def memory_info(self):
            raise OSError("access denied")

    mon = ResourceMonitor(process=Broken())
    with mon.stage("x") as m:
        pass
    assert m.process_rss_mb is None and m.latency_ms is not None


# ===================================================================== energy
def test_energy_is_unavailable_by_default_and_never_invented():
    reading = EnergyMeter().stop()
    assert reading.status == ENERGY_UNAVAILABLE and reading.joules is None
    assert "no wattage is estimated" in reading.note


def test_external_cumulative_meter_mocked():
    values = iter([1000.0, 1012.5])
    meter = CumulativeEnergyMeter(lambda: next(values), method="mock USB meter")
    meter.start()
    reading = meter.stop()
    assert reading.status == ENERGY_MEASURED and reading.joules == pytest.approx(12.5)
    assert "whole device" in reading.note


@pytest.mark.parametrize("seq", [[10.0, 5.0], [float("nan"), 3.0], [1.0, float("inf")]])
def test_external_meter_invalid_values_fail_without_a_guess(seq):
    it = iter(seq)
    meter = CumulativeEnergyMeter(lambda: next(it))
    meter.start()
    reading = meter.stop()
    assert reading.status == ENERGY_FAILED and reading.joules is None


def test_external_meter_read_errors_fail_cleanly():
    def broken():
        raise OSError("meter unplugged")

    meter = CumulativeEnergyMeter(broken)
    meter.start()
    assert meter.stop().status == ENERGY_FAILED


# =========================================================== 9. invalid measurements
@pytest.mark.parametrize("field_name", ["latency_ms", "process_cpu_percent", "process_rss_mb",
                                        "system_available_memory_mb", "python_alloc_peak_mb"])
@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), "fast", True])
def test_invalid_values_are_discarded_with_a_warning(field_name, bad):
    m = sanitize(StageMeasurement(name="x", **{field_name: bad}))
    assert getattr(m, field_name) is None and any(field_name in w for w in m.warnings)


def test_system_cpu_over_100_and_bad_delta_are_discarded():
    m = sanitize(StageMeasurement(name="x", latency_ms=5.0, system_cpu_percent=140.0, process_rss_delta_mb=float("nan")))
    assert m.system_cpu_percent is None and m.process_rss_delta_mb is None and len(m.warnings) == 2


def test_negative_rss_delta_is_kept_because_memory_can_be_released():
    m = sanitize(StageMeasurement(name="x", latency_ms=5.0, process_rss_delta_mb=-12.0))
    assert m.process_rss_delta_mb == -12.0 and m.warnings == []


def test_a_backwards_clock_is_discarded_mocked():
    mon = ResourceMonitor(clock=FakeClock(5.0, 4.0), cpu_clock=FakeClock(1.0, 1.0), process=None)
    with mon.stage("x") as m:
        pass
    assert m.latency_ms is None and m.process_cpu_percent is None and not m.cpu_reliable
    assert any("latency_ms" in w for w in m.warnings)


def test_invalid_measurements_are_reported_by_the_budget_check():
    status = check_budget(ResourcePolicy.from_config(), frame_ms=float("nan"), session_ms=-3, process_memory_mb=100.0)
    assert status.within_budget and len(status.warnings) == 2 and all("invalid" in w for w in status.warnings)


# ============================================================== 8. logging
def fixed_clock():
    return datetime(2032, 3, 4, 5, 6, 7, tzinfo=timezone.utc)


def test_log_record_has_required_fields_and_no_personal_data(tmp_path):
    mon = ResourceMonitor()
    with mon.stage("detection"):
        busy(0.01)
    with mon.stage("total"):
        pass
    pm = PipelineMeasurement(device=device_info(), stages=list(mon.measurements), total_ms=12.3, input_kind="synthetic")
    log = ResourceLogger(tmp_path / "sub" / "r.jsonl", clock=fixed_clock)
    assert log.log(pm)
    row = log.read_all()[0]
    for key in ("timestamp", "device", "stages", "total_pipeline_ms", "process_rss_mb", "energy_status", "within_budget"):
        assert key in row, key
    assert row["timestamp"] == "2032-03-04T05:06:07+00:00" and row["device"] == "cpu"
    assert row["energy_status"] == ENERGY_UNAVAILABLE and row["energy_joules"] is None
    stage = row["stages"][0]
    for key in ("name", "latency_ms", "process_cpu_percent", "system_cpu_percent", "process_rss_mb"):
        assert key in stage
    text = json.dumps(row).lower()
    assert not any(k in text for k in ("embedding\"", "pixel", "candidate", "label", "c:\\\\users"))


def test_log_appends_and_skips_corrupt_lines(tmp_path):
    log = ResourceLogger(tmp_path / "r.jsonl")
    log.log(PipelineMeasurement(total_ms=1.0))
    with open(log.path, "a", encoding="utf-8") as fh:
        fh.write("{oops\n")
    log.log(PipelineMeasurement(total_ms=2.0))
    assert [r["total_pipeline_ms"] for r in log.read_all()] == [1.0, 2.0]


def test_log_write_failure_returns_false(tmp_path):
    d = tmp_path / "dir.jsonl"
    d.mkdir()
    assert ResourceLogger(d).log(PipelineMeasurement()) is False


def test_log_refuses_nan_rather_than_writing_invalid_json(tmp_path):
    log = ResourceLogger(tmp_path / "r.jsonl")
    assert log.log(PipelineMeasurement(total_ms=float("nan"))) is False
    assert log.read_all() == []


def test_default_log_location_is_local():
    assert ResourceLogger().path == config.RESOURCE_LOG_FILE and config.RESOURCE_LOG_FILE.parent == config.DATA_DIR


# ================================================ 10. CPU-only pipeline [MOCKED models, REAL timing]
class FakeDetector:
    def __init__(self, boxes=None, probs=None):
        self.boxes, self.probs = boxes, probs

    def detect(self, img, landmarks=False):
        return self.boxes, self.probs, None


class FixedModel(torch.nn.Module):
    def __init__(self, vec):
        super().__init__()
        self.vec = torch.from_numpy(np.asarray(vec, np.float32))
        self.dummy = torch.nn.Parameter(torch.zeros(3))

    def forward(self, batch):
        return self.vec.unsqueeze(0).repeat(batch.shape[0], 1)


def _world(tmp_path, vec_axis=1):
    from modules.conformal_calibration import CalibrationInput, build_calibration_set
    from modules.face_recognition import EMBEDDING_DIM, EnrollmentDB

    def unit(i):
        v = np.zeros(EMBEDDING_DIM, np.float32)
        v[i] = 1
        return v

    def stranger(sim, axis):
        v = np.zeros(EMBEDDING_DIM, np.float64)
        v[0], v[axis] = sim, math.sqrt(1 - sim * sim)
        return v.astype(np.float32)

    gallery = EnrollmentDB(np.stack([unit(0), unit(1), unit(2)]), ["alice", "bob", "carol"], "vggface2")
    cal = build_calibration_set(
        [CalibrationInput(f"c{i}", f"s{i}", stranger(0.02 * i, 200 + i), "GOOD") for i in range(30)], gallery
    ).calibration_set
    paths = []
    for k in range(4):
        p = tmp_path / f"f{k}.png"
        Image.fromarray(np.clip(np.random.default_rng(k).normal(128, 60, (160, 160, 3)), 0, 255).astype(np.uint8)).save(p)
        paths.append(p)
    det = FakeDetector(np.array([[10.0, 10.0, 110.0, 110.0]]), np.array([0.99]))
    cache = ModelCache(model_loader=lambda: FixedModel(unit(vec_axis)), detector_loader=lambda: det)
    return gallery, cal, paths, cache, unit


def test_monitored_frame_times_every_stage_on_cpu(tmp_path):
    gallery, cal, paths, cache, unit = _world(tmp_path)
    log = ResourceLogger(tmp_path / "r.jsonl")
    pipe = MonitoredPipeline(cal, gallery, cache=cache, resource_logger=log)
    frame, decision, pm = pipe.process_frame(paths[0], input_kind="synthetic")
    names = [s.name for s in pm.stages]
    assert names == ["model_load:mtcnn", "model_load:facenet", "detection", "embedding", "quality",
                     "open_set", "conformal", "decision", "total"]
    assert all(s.latency_ms is not None and s.latency_ms >= 0 for s in pm.stages)
    assert pm.total_ms == pm.stage("total").latency_ms and pm.device["effective_device"] == "cpu"
    assert pm.energy.status == ENERGY_UNAVAILABLE and frame.open_set.best_candidate == "bob"
    assert decision is not None and len(log.read_all()) == 1
    # second frame: models are reused, so no load stages
    _, _, pm2 = pipe.process_frame(paths[1])
    assert not any(s.name.startswith("model_load") for s in pm2.stages) and cache.loads == 2


def test_monitoring_does_not_change_recognition_results(tmp_path):
    """The instrumented path must give exactly the results of the uninstrumented Step 3/6/7 code."""
    from modules.face_recognition import extract_embeddings
    from modules.open_set_recognition import recognize_embedding

    gallery, cal, paths, cache, unit = _world(tmp_path)
    pipe = MonitoredPipeline(cal, gallery, cache=cache)
    frame, _, _ = pipe.process_frame(paths[0])
    plain = extract_embeddings(paths[0], model=cache.model, detector=cache.detector)
    plain_os = recognize_embedding(plain.embeddings[0], enrollment=gallery, quality_category=frame.quality.category)
    plain_cf = cal.evaluate_embedding(plain.embeddings[0], gallery, "pooled", frame.quality.category)
    assert frame.open_set.best_score == plain_os.best_score and frame.open_set.outcome == plain_os.outcome
    assert frame.conformal.p_value == plain_cf.p_value and frame.conformal.n_calibration == plain_cf.n_calibration


def test_monitored_frame_handles_bad_images(tmp_path):
    gallery, cal, paths, cache, unit = _world(tmp_path)
    pipe = MonitoredPipeline(cal, gallery, cache=cache)
    frame, decision, pm = pipe.process_frame(tmp_path / "missing.png")
    assert frame.error and decision is None and pm.total_ms is not None
    assert [s.name for s in pm.stages if not s.name.startswith("model_load")] == ["detection", "total"]
    cache2 = ModelCache(model_loader=cache._model_loader, detector_loader=lambda: FakeDetector(None, [None]))
    frame, decision, _ = MonitoredPipeline(cal, gallery, cache=cache2).process_frame(paths[0])
    assert "No face" in frame.error


def test_pipeline_failure_is_reported_not_hidden(tmp_path):
    gallery, cal, paths, cache, unit = _world(tmp_path)

    class Exploding(torch.nn.Module):
        def forward(self, batch):
            raise RuntimeError("out of memory (mock)")

    cache._model = Exploding()
    frame, decision, pm = MonitoredPipeline(cal, gallery, cache=cache).process_frame(paths[0])
    assert frame.error and decision is None


def test_monitored_session_matches_step9_and_logs(tmp_path):
    gallery, cal, paths, cache, unit = _world(tmp_path)
    log = ResourceLogger(tmp_path / "r.jsonl")
    pipe = MonitoredPipeline(cal, gallery, cache=cache, resource_logger=log)
    mgr, session, frames = run_monitored_session(paths, pipe)
    assert mgr.last_decision.action == "ACCEPT" and mgr.frames_processed == 2 and len(frames) == 2
    assert session.kind == "session" and session.total_ms > 0 and session.energy.status == ENERGY_UNAVAILABLE
    assert [r["kind"] for r in log.read_all()] == ["frame", "frame", "session"]


def test_enforce_mode_stops_the_session_early_and_records_it(tmp_path):
    gallery, cal, paths, cache, unit = _world(tmp_path)
    pol = ResourcePolicy.from_config({"mode": "enforce", "max_frame_ms": 1e-6})  # every frame is over budget
    pipe = MonitoredPipeline(cal, gallery, cache=cache, policy=pol)
    mgr, session, frames = run_monitored_session(paths, pipe)
    assert len(frames) == 1 and mgr.frames_processed == 1
    assert mgr.last_decision.action not in ("ACCEPT", "REJECT")  # no identity claim was forced
    assert mgr.stop_reason == "INPUT_EXHAUSTED" and session.budget.changes and not session.budget.allow_more_work
    assert any("stopped early" in n for n in session.notes)


def test_warn_mode_never_changes_the_session_outcome(tmp_path):
    gallery, cal, paths, cache, unit = _world(tmp_path)
    tight = ResourcePolicy.from_config({"mode": "warn", "max_frame_ms": 1e-6})
    mgr_w, session_w, _ = run_monitored_session(paths, MonitoredPipeline(cal, gallery, cache=cache, policy=tight))
    mgr_n, _, _ = run_monitored_session(paths, MonitoredPipeline(cal, gallery, cache=cache))
    assert mgr_w.last_decision.action == mgr_n.last_decision.action and mgr_w.frames_processed == mgr_n.frames_processed
    assert not session_w.budget.within_budget and session_w.budget.changes == []


def test_frame_cap_lower_than_sequential_limit_is_recorded(tmp_path):
    gallery, cal, paths, cache, unit = _world(tmp_path, vec_axis=300)  # weak-evidence frames never terminate early
    pol = ResourcePolicy.from_config({"mode": "enforce", "max_frames": 2})
    mgr, session, frames = run_monitored_session(paths * 2, MonitoredPipeline(cal, gallery, cache=cache, policy=pol))
    assert any("caps the session at 2" in c for c in session.budget.changes)


def test_enhancement_timing_is_separate_and_only_on_request(tmp_path):
    gallery, cal, paths, cache, unit = _world(tmp_path)
    pipe = MonitoredPipeline(cal, gallery, cache=cache)
    _, _, pm = pipe.process_frame(paths[0])
    assert pm.stage("enhancement") is None  # not run unless asked
    crop = np.clip(np.random.default_rng(0).normal(40, 10, (100, 100, 3)), 0, 255).astype(np.uint8)
    result, m = pipe.measure_enhancement(crop)
    assert m.name == "enhancement" and m.latency_ms > 0 and result.ok


def test_monitored_pipeline_writes_nothing_into_face_data_folders(tmp_path):
    gallery, cal, paths, cache, unit = _world(tmp_path)
    watched = [config.ENROLLMENT_DIR, config.CALIBRATION_DIR, config.TEST_DIR]
    before = [sorted(p.name for p in d.rglob("*")) for d in watched]
    run_monitored_session(paths, MonitoredPipeline(cal, gallery, cache=cache))
    assert [sorted(p.name for p in d.rglob("*")) for d in watched] == before


def test_real_models_run_a_cpu_only_frame(real_cache, tmp_path):
    """[REAL MODEL] Real MTCNN + FaceNet on a synthetic noise image: checks the stages run on the CPU."""
    gallery, cal, paths, _, unit = _world(tmp_path)
    pipe = MonitoredPipeline(cal, gallery, cache=real_cache)
    frame, decision, pm = pipe.process_frame(paths[0], input_kind="synthetic")
    assert pm.device["effective_device"] == "cpu" and pm.stage("detection").latency_ms > 0
    # A noise image normally contains no face, so the pipeline should stop after detection.
    assert frame.error is not None or frame.open_set is not None
