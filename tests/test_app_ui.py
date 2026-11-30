"""Streamlit UI tests for app.py using streamlit.testing.v1.AppTest.

ALL tests in this file are [MOCKED UI] tests: the MTCNN detector and FaceNet model are replaced
by fakes and the images are generated. They check page rendering, navigation, widgets and the
wiring to ui/services.py. They do not run the pretrained models (see tests/test_ui_services.py
for the one real-model app-path test) and say nothing about recognition accuracy.

AppTest cannot drive the browser file-upload widget, so uploads are injected into session state
exactly as the app stores them after validation (ui.services.validate_upload). The upload
validation itself is tested through views._sync_single with a fake uploaded-file object.

Every test points the app at a pytest temp folder; nothing is written to data/.
"""
import io
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

import config
from modules.conformal_calibration import CalibrationInput, build_calibration_set, save_calibration
from modules.face_recognition import EMBEDDING_DIM, EnrollmentDB, ModelLoadError, load_enrollment, save_enrollment
from modules.resource_monitor import ModelCache
from ui import services as S
from ui import views as V

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")


# ---------------------------------------------------------------- fakes
def unit(i):
    v = np.zeros(EMBEDDING_DIM, np.float32)
    v[i] = 1.0
    return v


def stranger(sim, axis):
    v = np.zeros(EMBEDDING_DIM, np.float64)
    v[0], v[axis] = sim, math.sqrt(1 - sim * sim)
    return v.astype(np.float32)


class FakeDetector:
    def __init__(self, n_faces=1):
        self.n_faces = n_faces

    def detect(self, img, landmarks=False):
        if self.n_faces == 0:
            return None, [None], None
        boxes = np.array([[20.0 + 90 * k, 20.0, 100.0 + 90 * k, 120.0] for k in range(self.n_faces)])
        return boxes, np.array([0.99] * self.n_faces), None


class QueueModel(torch.nn.Module):
    def __init__(self, vectors):
        super().__init__()
        self.vectors, self.calls = [np.asarray(v, np.float32) for v in vectors], 0
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, batch):
        out = []
        for _ in range(batch.shape[0]):
            out.append(self.vectors[min(self.calls, len(self.vectors) - 1)])
            self.calls += 1
        return torch.from_numpy(np.stack(out))


def use_models(vectors=(None,), n_faces=1, fail=False):
    vecs = [unit(1) if v is None else v for v in vectors]
    model, det = QueueModel(vecs), FakeDetector(n_faces)

    def model_loader():
        if fail:
            raise ModelLoadError("Could not load FaceNet 'vggface2' model: mocked missing weights")
        return model

    S.set_cache(ModelCache(model_loader=model_loader, detector_loader=lambda: det))


def png(seed=0, mean=128):
    arr = np.clip(np.random.default_rng(seed).normal(mean, 50, (200, 200, 3)), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def upload(seed=0):
    return S.validate_upload(f"img{seed}.png", png(seed))


@pytest.fixture
def paths(tmp_path):
    p = S.DataPaths.under(tmp_path / "data")
    S.set_paths(p)
    use_models()
    yield p
    S.set_paths(None)
    S.set_cache(None)


def gallery(paths):
    save_enrollment(EnrollmentDB(np.stack([unit(0), unit(1), unit(2)]), ["alice", "bob", "carol"], "vggface2"),
                    paths.enrollment)


def calibration(paths, n=30):
    cal = build_calibration_set(
        [CalibrationInput(f"c{i}", f"stranger_{i}", stranger(0.02 * i, 200 + i), "GOOD") for i in range(n)],
        load_enrollment(paths.enrollment)).calibration_set
    save_calibration(cal, paths.calibration)


def app(page="Home", **state):
    at = AppTest.from_file(APP, default_timeout=60)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    if page != "Home":
        at.sidebar.radio(key="nav").set_value(page).run()
    return at


def texts(at):
    parts = [m.value for m in at.markdown] + [e.value for e in at.error] + [w.value for w in at.warning] + \
            [i.value for i in at.info] + [s.value for s in at.success] + [c.value for c in at.caption]
    return "\n".join(str(p) for p in parts)


def no_problems(at):
    assert not at.exception, [e.value for e in at.exception]


# ====================================================== 1. startup
def test_app_starts_and_shows_the_prototype_notice(paths):
    at = app()
    no_problems(at)
    assert at.title[0].value.startswith("Conformal Risk-Calibrated")
    assert any("Research prototype, not a production biometric security system" in i.value for i in at.info)
    # the sidebar shows friendly labels; the radio values (page names) are unchanged\n    from ui import theme\n    assert list(at.sidebar.radio(key="nav").options) == [theme.nav_label(p) for p in V.PAGES]
    assert not at.error


def test_plain_python_run_prints_how_to_start():
    out = subprocess.run([sys.executable, APP], capture_output=True, text=True, timeout=120, cwd=str(ROOT))
    assert out.returncode == 0 and "streamlit run app.py" in out.stdout


def test_streamlit_config_keeps_the_app_local():
    text = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert "gatherUsageStats = false" in text and 'address = "localhost"' in text


# =========================================== 2. navigation and page rendering
@pytest.mark.parametrize("page", V.PAGES)
def test_every_page_renders_without_errors(paths, page):
    at = app(page)
    no_problems(at)
    assert not at.error, [e.value for e in at.error]
    assert at.title[0].value


def test_page_error_is_contained_and_no_traceback_is_shown(paths, monkeypatch):
    def broken():
        raise RuntimeError("secret detail")

    monkeypatch.setitem(V.RENDERERS, "Decision history", broken)
    at = app("Decision history")
    no_problems(at)
    assert any("unexpected error (RuntimeError)" in e.value for e in at.error)
    assert "secret detail" not in texts(at)


# =================================================== 3. missing models
def test_missing_model_files_are_reported_on_recognition(paths):
    use_models(fail=True)
    at = app("Face recognition", rec_upload=upload())
    at.button(key="rec_analyze").click().run()
    no_problems(at)
    assert any("mocked missing weights" in e.value and "downloaded once" in e.value for e in at.error)


def test_missing_model_files_are_reported_on_resources_page(paths):
    use_models(fail=True)
    at = app("Resource monitoring")
    at.button(key="res_load").click().run()
    no_problems(at)
    assert any("mocked missing weights" in e.value for e in at.error)


# ==================================================== 4. enrollment flow
def enroll_via_ui(at, label="person_001", consent=True):
    at.text_input(key="enroll_label").input(label)
    if consent:
        at.checkbox(key="enroll_consent").check()
    at.run()
    at.button(key="enroll_submit").click().run()
    return at


def test_enrollment_flow_stores_data_locally(paths):
    use_models([unit(4)])
    at = enroll_via_ui(app("Face enrollment", enroll_upload=upload()))
    no_problems(at)
    assert any("Enrolled 'person_001'" in s.value for s in at.success)
    assert load_enrollment(paths.enrollment).labels == ["person_001"]


def test_enrollment_without_consent_is_refused(paths):
    at = enroll_via_ui(app("Face enrollment", enroll_upload=upload()), consent=False)
    assert any("permission" in e.value for e in at.error) and not paths.enrollment.exists()


def test_enrollment_detect_preview(paths):
    use_models(n_faces=2)
    at = app("Face enrollment", enroll_upload=upload())
    at.button(key="enroll_detect").click().run()
    no_problems(at)
    assert "2 face(s) detected" in texts(at)


def test_repeated_enroll_click_does_not_add_a_second_sample(paths):
    use_models([unit(4)])
    at = enroll_via_ui(app("Face enrollment", enroll_upload=upload()))
    assert any("Enrolled" in s.value for s in at.success)
    at.checkbox(key="enroll_confirm_label").check().run()  # the label now exists, so confirmation is offered
    at.button(key="enroll_submit").click().run()
    assert any("already enrolled" in e.value for e in at.error)
    assert load_enrollment(paths.enrollment).labels == ["person_001"]


def test_enrolling_with_ready_calibration_asks_for_confirmation(paths):
    gallery(paths)
    calibration(paths)
    use_models([unit(9)])
    at = enroll_via_ui(app("Face enrollment", enroll_upload=upload()), label="dave")
    assert any("calibration" in w.value for w in at.warning) and len(load_enrollment(paths.enrollment).labels) == 3
    at.checkbox(key="enroll_confirm_cal").check().run()
    at.button(key="enroll_submit").click().run()
    assert len(load_enrollment(paths.enrollment).labels) == 4
    assert any("stale" in w.value for w in at.warning)


def test_corrupt_enrollment_file_is_shown_and_left_untouched(paths):
    paths.enrollment.parent.mkdir(parents=True)
    paths.enrollment.write_bytes(b"corrupt")
    at = enroll_via_ui(app("Face enrollment", enroll_upload=upload()))
    no_problems(at)
    assert any("cannot be read" in e.value for e in at.error)
    assert paths.enrollment.read_bytes() == b"corrupt"


# =================================================== 5. recognition flow
def analyse(at):
    at.button(key="rec_analyze").click().run()
    return at


def test_recognition_flow_accepts_a_synthetic_match(paths):
    gallery(paths)
    calibration(paths)
    use_models([unit(1)])
    at = analyse(app("Face recognition", rec_upload=upload()))
    no_problems(at)
    body = texts(at)
    assert "ACCEPT: all acceptance criteria were met (provisional)." in body
    assert "Calibration status: READY" in body
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Candidate identity"] == "bob" and metrics["Conformal p-value"] == f"{1 / 31:.4f}"
    assert "NOT the probability that the person is genuine" in body
    assert at.button(key="rec_analyze").disabled  # duplicate submission prevented


def test_recognition_with_enhancement_shows_both_versions(paths):
    gallery(paths)
    calibration(paths)
    use_models([unit(1), unit(1)])
    dark = S.validate_upload("dark.png", png(mean=30))
    at = app("Face recognition", rec_upload=dark)
    at.checkbox(key="rec_enhance").check().run()
    analyse(at)
    no_problems(at)
    rep = at.session_state["rec_report"]
    assert rep.enhancement.was_enhanced and rep.enhanced is not None
    assert np.array_equal(rep.enhancement.original, rep.crop)  # the original crop is kept unchanged
    assert "### Original and enhanced face crop" in texts(at)
    subheaders = [s.value for s in at.subheader]
    assert "Decision for the original image" in subheaders and "Decision for the enhanced image" in subheaders
    assert "does not use a p-value computed on the enhanced image" in texts(at)


def test_recognition_reports_no_face(paths):
    gallery(paths)
    use_models(n_faces=0)
    at = analyse(app("Face recognition", rec_upload=upload()))
    no_problems(at)
    assert any("No face was detected" in e.value for e in at.error)


# ================================================== 6. missing calibration
def test_recognition_without_calibration_explains_and_does_not_decide(paths):
    gallery(paths)
    use_models([unit(1)])
    at = analyse(app("Face recognition", rec_upload=upload()))
    no_problems(at)
    body = texts(at)
    assert "Calibration status: MISSING" in body and "cannot ACCEPT or REJECT on evidence" in body
    assert "CAPTURE_ANOTHER_FRAME" in body and "ACCEPT: all acceptance" not in body


def test_sequence_mode_without_calibration_explains(paths):
    gallery(paths)
    at = app("Face recognition", seq_uploads=[upload(0), upload(1)])
    at.button(key="seq_run").click().run()
    no_problems(at)
    assert any("needs a ready calibration" in e.value for e in at.error)


def test_sequence_mode_with_calibration_runs_a_session(paths):
    gallery(paths)
    calibration(paths)
    use_models([unit(1)])
    at = app("Face recognition", seq_uploads=[upload(i) for i in range(3)])
    at.button(key="seq_run").click().run()
    no_problems(at)
    assert "Session decision (from the accumulated evidence)" in [s.value for s in at.subheader]
    assert "TERMINAL_ACTION" in texts(at)


# ===================================================== 7. calibration flow
def test_calibration_flow_from_uploads(paths):
    gallery(paths)
    use_models([stranger(0.02 * i, 300 + i) for i in range(25)])
    at = app("Calibration", cal_uploads=[upload(i) for i in range(25)])
    no_problems(at)
    assert "Calibration status: MISSING" in texts(at)
    at.text_input(key="cal_identity").input("stranger_001").run()
    at.button(key="cal_add").click().run()
    assert any("Added 25 sample(s)" in s.value for s in at.success)
    at.button(key="cal_build").click().run()
    no_problems(at)
    assert any("Saved 25 calibration sample(s)" in s.value for s in at.success)
    assert paths.calibration.exists() and S.calibration_status(paths).state == "READY"
    assert "Calibration status: READY" in texts(app("Calibration"))


def test_calibration_rejects_an_enrolled_identity(paths):
    gallery(paths)
    at = app("Calibration", cal_uploads=[upload(0)])
    at.text_input(key="cal_identity").input("bob").run()
    at.button(key="cal_add").click().run()
    assert any("NOT enrolled" in e.value for e in at.error)


def test_insufficient_calibration_is_explained(paths):
    gallery(paths)
    calibration(paths, n=5)
    at = app("Calibration")
    no_problems(at)
    body = texts(at)
    assert "Calibration status: INSUFFICIENT" in body and "at least 19" in body
    assert {m.label: m.value for m in at.metric}["Calibration samples"] == "5"


def test_separation_check_reports_overlap(paths):
    gallery(paths)
    calibration(paths)
    at = app("Calibration")
    at.text_area(key="cal_test_ids").input("stranger_4, bob").run()
    at.button(key="cal_check").click().run()
    no_problems(at)
    assert any("Overlap found" in e.value for e in at.error)


def test_existing_calibration_needs_replace_confirmation(paths):
    gallery(paths)
    calibration(paths)
    before = paths.calibration.read_bytes()
    pending = [CalibrationInput(f"n{i}", f"other_{i}", stranger(0.03 * i, 260 + i), "GOOD") for i in range(20)]
    at = app("Calibration", cal_pending=pending)
    at.button(key="cal_build").click().run()
    assert any("already exists" in e.value for e in at.error) and paths.calibration.read_bytes() == before
    at.checkbox(key="cal_overwrite").check().run()
    at.button(key="cal_build").click().run()
    assert any("Saved 20" in s.value for s in at.success) and list(paths.trash.iterdir())


# =============================================== 8. decision result rendering
def test_decision_explanation_page_shows_the_latest_decision(paths):
    gallery(paths)
    calibration(paths)
    use_models([stranger(0.05, 400)])
    at = analyse(app("Face recognition", rec_upload=upload()))
    at.sidebar.radio(key="nav").set_value("Decision explanation").run()
    no_problems(at)
    body = texts(at)
    assert "REJECT: no identity is granted." in body
    assert "Latest single-image decision (original image)" in [s.value for s in at.subheader]
    assert "NOT the probability that the person is genuine" in body
    assert {m.label: m.value for m in at.metric}["Candidate identity"] == "alice"
    assert "only the closest enrolled identity" in body


def test_decision_explanation_without_a_decision(paths):
    at = app("Decision explanation")
    assert "No decision yet" in texts(at)


# ================================================ 9. resource monitoring display
def test_resource_page_shows_device_energy_and_latest_measurements(paths):
    gallery(paths)
    use_models([unit(1)])
    at = analyse(app("Face recognition", rec_upload=upload()))
    at.sidebar.radio(key="nav").set_value("Resource monitoring").run()
    no_problems(at)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Execution device"] == "cpu"
    assert any("Energy: NOT MEASURED" in w.value for w in at.warning)
    assert len(at.dataframe) >= 2  # stage table + policy table (+ log)
    stage_df = next(df.value for df in at.dataframe if "stage" in df.value.columns)
    assert "detection" in list(stage_df["stage"]) and "total" in list(stage_df["stage"])
    assert "model" in next(df.value for df in at.dataframe if "model" in df.value.columns).columns


# ======================================================== 10. invalid uploads
def _sync_script(name, data):
    """Runs inside AppTest: feeds a fake uploaded file to the app's real widget-sync function."""
    import streamlit as st

    from ui import views

    class F:
        def __init__(self, n, d):
            self.name, self._d, self.size, self.file_id = n, d, len(d), n

        def getvalue(self):
            return self._d

    views._sync_single(F(name, data), "rec_upload")
    st.text(f"error={st.session_state.get('rec_upload_error')}")
    st.text(f"accepted={st.session_state.get('rec_upload') is not None}")


def _run_sync(name, data):
    at = AppTest.from_function(_sync_script, args=(name, data), default_timeout=60).run()
    no_problems(at)
    return " | ".join(t.value for t in at.text)


@pytest.mark.parametrize(
    "name, data, expected",
    [("x.gif", png(), "not allowed"), ("x.png", b"", "empty"), ("x.png", b"not an image", "could not be read"),
     ("x.png", png()[:150], "could not be read")],
)
def test_invalid_uploads_are_rejected_with_a_message(name, data, expected):
    out = _run_sync(name, data)
    assert expected in out and "accepted=False" in out


def test_valid_upload_is_accepted_by_the_widget_sync():
    out = _run_sync("good.png", png())
    assert "error=None" in out and "accepted=True" in out

# ==================================================== 11. local data storage
def test_ui_session_writes_only_expected_local_files(paths):
    use_models([unit(4), unit(4)])
    at = enroll_via_ui(app("Face enrollment", enroll_upload=upload()))
    at.sidebar.radio(key="nav").set_value("Face recognition").run()
    at.session_state["rec_upload"] = upload(1)
    at.run()
    at.button(key="rec_analyze").click().run()
    files = sorted(p.relative_to(paths.trash.parent).as_posix() for p in paths.trash.parent.rglob("*") if p.is_file())
    assert files == ["decision_log.jsonl", "enrollment/enrollment_db.npz", "resource_log.jsonl"]


def test_move_to_trash_through_the_ui_needs_the_typed_word(paths):
    gallery(paths)
    at = app("Local data and privacy")
    at.selectbox(key="data_item").set_value("enrollment").run()
    at.text_input(key="data_confirm").input("yes").run()
    at.button(key="data_trash").click().run()
    assert any("Type DELETE" in e.value for e in at.error) and paths.enrollment.exists()
    at.text_input(key="data_confirm").input("DELETE").run()
    at.button(key="data_trash").click().run()
    no_problems(at)
    assert not paths.enrollment.exists() and len(list(paths.trash.iterdir())) == 1


def test_history_shows_summaries_without_images(paths):
    gallery(paths)
    calibration(paths)
    use_models([unit(1)])
    at = analyse(app("Face recognition", rec_upload=upload()))
    at.sidebar.radio(key="nav").set_value("Decision history").run()
    no_problems(at)
    df = at.dataframe[0].value
    assert list(df["action"]) == ["ACCEPT"] and "timestamp" in df.columns and "candidate" not in df.columns
    assert not at.get("imgs")  # no images are rendered on the history page


# ===================================================== 12. error handling, memory
def test_clear_memory_removes_uploads_and_results(paths):
    gallery(paths)
    use_models([unit(1)])
    at = analyse(app("Face recognition", rec_upload=upload()))
    assert "rec_report" in at.session_state
    at.sidebar.button(key="sidebar_clear").click().run()
    no_problems(at)
    for key in ("rec_upload", "rec_report", "enroll_upload", "cal_pending"):
        assert key not in at.session_state
    assert at.session_state["uploader_nonce"] >= 1


def test_out_of_range_face_selection_is_handled(paths):
    gallery(paths)
    use_models([unit(1), unit(2)], n_faces=2)
    at = analyse(app("Face recognition", rec_upload=upload()))
    no_problems(at)
    assert at.selectbox(key="rec_face").options == ["Face 1 (detection confidence 0.99)", "Face 2 (detection confidence 0.99)"]
    at.selectbox(key="rec_face").set_value(1).run()
    at.button(key="rec_analyze").click().run()
    no_problems(at)
    assert at.session_state["rec_report"].face_index == 1
