"""Streamlit pages. Logic lives in ui/services.py; display helpers in ui/components.py.

Session-state keys hold uploads and results in memory only. "Clear uploaded images from memory"
removes them and resets the upload widgets.
"""
from __future__ import annotations

from typing import Any, List, Optional

import streamlit as st

import config
from modules.conformal_calibration import POOLED, QUALITY, QUALITY_CATEGORIES
from modules.decision_engine import ACCEPT, CAPTURE_ANOTHER_FRAME, ENHANCE_AND_RETRY, REJECT, DecisionPolicy
from modules.resource_monitor import ResourcePolicy, device_info
from ui import components as C
from ui import services as S
from ui import theme as T

PAGES = ["Home", "Face enrollment", "Face recognition", "AI Face Restoration", "Calibration", "Decision explanation",
         "Resource monitoring", "Decision history", "Local data and privacy"]

# Session keys that may hold image data, embeddings or results derived from them.
MEMORY_KEYS = ("enroll_upload", "enroll_upload_sig", "enroll_upload_error", "enroll_preview", "enroll_outcome",
               "rec_upload", "rec_upload_sig", "rec_upload_error", "rec_report", "rec_report_key",
               "seq_uploads", "seq_upload_errors", "seq_result",
               "rst_upload", "rst_upload_sig", "rst_upload_error", "rst_result", "rst_key",
               "cal_uploads", "cal_upload_errors", "cal_pending", "cal_last", "cal_separation")


def clear_memory() -> None:
    for k in MEMORY_KEYS:
        st.session_state.pop(k, None)
    st.session_state["enroll_hashes"] = set()
    st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1


# ------------------------------------------------------------------ uploads
def _uploader(label: str, key: str, multiple: bool = False):
    nonce = st.session_state.setdefault("uploader_nonce", 0)
    return st.file_uploader(label, type=list(config.UI["allowed_extensions"]), accept_multiple_files=multiple,
                            key=f"{key}_widget_{nonce}",
                            help=f"JPG, PNG or BMP, up to {config.UI['max_upload_mb']} MB. Kept in memory only.")


def _sync_single(file, key: str, dependents: tuple = ()) -> None:
    """Validate a newly uploaded file into session_state[key]; drop results derived from an older upload."""
    sig_key = f"{key}_sig"
    if file is None:
        if st.session_state.get(sig_key) is not None:  # the user removed the file from the widget
            for k in (key, sig_key, f"{key}_error") + dependents:
                st.session_state.pop(k, None)
        return
    sig = (file.name, file.size, getattr(file, "file_id", None))
    if st.session_state.get(sig_key) == sig:
        return
    st.session_state[sig_key] = sig
    for k in dependents:
        st.session_state.pop(k, None)
    try:
        st.session_state[key] = S.validate_upload(file.name, file.getvalue())
        st.session_state[f"{key}_error"] = None
    except S.UploadError as exc:
        st.session_state[key] = None
        st.session_state[f"{key}_error"] = str(exc)


def _sync_multi(files, key: str) -> None:
    if not files:
        return
    sig = tuple((f.name, f.size, getattr(f, "file_id", None)) for f in files)
    if st.session_state.get(f"{key}_sig") == sig:
        return
    st.session_state[f"{key}_sig"] = sig
    ok, errors = [], []
    for f in files:
        try:
            ok.append(S.validate_upload(f.name, f.getvalue()))
        except S.UploadError as exc:
            errors.append(f"{S._SAFE_NAME.sub('_', f.name)[:80]}: {exc}")
    st.session_state[key], st.session_state[f"{key.rstrip('s')}_errors"] = ok, errors


# ===================================================================== home
def render_home() -> None:
    st.title("Conformal Risk-Calibrated Uncertainty-Gated Decision Making")
    st.markdown("#### for Resource-Aware Edge-Based Face Recognition Under Poor Image Quality")
    C.prototype_banner()
    st.markdown(
        "**Research objective.** Study how a face-recognition system running on a laptop can decide *when not "
        "to decide*: instead of always naming the closest enrolled person, it combines similarity, a conformal "
        "p-value calibrated on people who are not enrolled, and image quality, and then accepts, rejects, asks "
        "for enhancement, or asks for another frame."
    )
    st.markdown("**Processing pipeline** (each step is a separate module in `modules/`):")
    st.markdown(
        "1. **Face detection** with MTCNN finds faces, boxes and landmarks.\n"
        "2. **Image quality assessment** measures blur, brightness, contrast and crop size.\n"
        "3. **Adaptive enhancement** (optional) applies denoising, gamma, CLAHE or sharpening, only where measurements point to a problem.\n"
        "4. **FaceNet embedding** turns the face into 512 numbers.\n"
        "5. **Open-set recognition** compares with the enrolled gallery and allows *no match*.\n"
        "6. **Conformal calibration** gives a p-value against unknown-person scores.\n"
        "7. **Uncertainty-gated decision**: ACCEPT, REJECT, ENHANCE_AND_RETRY or CAPTURE_ANOTHER_FRAME.\n"
        "8. **Sequential evidence** (several frames) and **resource monitoring** (latency, CPU, memory)."
    )
    enr, cal = S.enrollment_summary(), S.calibration_status()
    c1, c2, c3 = st.columns(3)
    c1.metric("Enrolled identities", len(enr.identities) if not enr.error else "file unreadable")
    c2.metric("Calibration", cal.state)
    c3.metric("Face models loaded", "yes" if S.model_status()["loaded"] else "not yet (loaded on first use)")
    st.markdown("**Typical order of use:** enroll people → build calibration from different, non-enrolled people "
                "→ recognise query images → read the decision explanation.")
    C.privacy_footer()


# =============================================================== enrollment
def render_enrollment() -> None:
    st.title("Face enrollment")
    st.warning("Enroll only people who have given their permission. Use a pseudonymous ID instead of a real name "
               "where possible. Images are not stored; only the 512-number embedding and the label are saved locally.")
    st.session_state.setdefault("enroll_hashes", set())
    summary = S.enrollment_summary()
    if summary.error:
        st.error(f"The enrollment file exists but cannot be read: {summary.error}. It will not be overwritten. "
                 "Move it away on the 'Local data and privacy' page if you want to start again.")
    elif summary.exists:
        with st.expander(f"Current gallery: {len(summary.identities)} identities, {summary.total_samples} samples"):
            st.dataframe([{"identity": k, "samples": v} for k, v in summary.identities.items()], hide_index=True)

    file = _uploader("Face image to enroll", "enroll")
    _sync_single(file, "enroll_upload", dependents=("enroll_preview", "enroll_outcome"))
    if st.session_state.get("enroll_upload_error"):
        st.error(f"Upload rejected: {st.session_state['enroll_upload_error']}")
    upload = st.session_state.get("enroll_upload")
    label = st.text_input("Identity label", key="enroll_label", max_chars=100,
                          help="Letters, digits, spaces and . _ ' - only. Prefer an ID such as person_001.")

    if upload is not None:
        left, right = st.columns([2, 1])
        preview = st.session_state.get("enroll_preview")
        if preview is None and right.button("Detect faces (preview)", key="enroll_detect"):
            with st.spinner("Detecting faces with MTCNN..."):
                faces, err = S.detect_preview(upload)
            st.session_state["enroll_preview"] = preview = (faces, err)
        if preview is not None:
            faces, err = preview
            if err:
                right.error(err)
            else:
                right.markdown(f"**{len(faces)} face(s) detected.** Enrollment needs exactly one.")
            left.image(S.draw_faces(upload.rgb, faces) if faces else upload.rgb, caption=upload.name, width="stretch")
        else:
            left.image(upload.rgb, caption=f"{upload.name} ({upload.width} x {upload.height})", width="stretch")

    consent = st.checkbox("This person has given permission to be enrolled for this research prototype.", key="enroll_consent")
    existing = None
    if label.strip() and not summary.error:
        existing = next((k for k in summary.identities if k.casefold() == label.strip().casefold()), None)
    confirm_label = st.checkbox(f"Add another sample to the existing identity '{existing}'.", key="enroll_confirm_label") \
        if existing else False
    cal_state = S.calibration_status().state
    confirm_cal = st.checkbox("I understand that the current calibration will become stale and must be rebuilt.",
                              key="enroll_confirm_cal") if cal_state in ("READY", "INSUFFICIENT") else False

    if st.button("Enroll", key="enroll_submit", type="primary", disabled=upload is None):
        with st.status("Enrolling: detecting face and computing the FaceNet embedding...", expanded=False) as box:
            outcome = S.enroll(upload, label, consent, confirm_label, confirm_cal, st.session_state["enroll_hashes"])
            box.update(label="Done" if outcome.ok else "Not enrolled", state="complete" if outcome.ok else "error")
        st.session_state["enroll_outcome"] = outcome
        st.rerun()  # redraw so the gallery summary and confirmation boxes reflect the new state
    outcome = st.session_state.get("enroll_outcome")
    if outcome is not None:
        (st.success if outcome.ok else st.error)(outcome.message)
        for n in outcome.needs_confirmation:
            st.warning(n)
        if outcome.calibration_now_stale:
            st.warning("The gallery changed, so the calibration is now stale. Rebuild it on the Calibration page.")
    C.privacy_footer()


# ============================================================== recognition
def _render_report(rep: S.RecognitionReport, upload) -> None:
    if rep.error:
        st.error(rep.error)
        return
    c1, c2 = st.columns([3, 2])
    c1.image(S.draw_faces(upload.rgb, rep.faces, highlight=rep.face_index), width="stretch",
             caption=f"Original image: {len(rep.faces)} face(s); analysed face {rep.face_index + 1} in red")
    with c2:
        st.markdown("**Image quality of the face crop**")
        C.quality_table(rep.quality)
    if rep.enhancement is not None:
        st.markdown("### Original and enhanced face crop")
        e1, e2 = st.columns(2)
        e1.image(rep.enhancement.original, caption="Original crop (unchanged)", width="stretch")
        if rep.enhancement.was_enhanced:
            e2.image(rep.enhancement.enhanced, caption=f"Enhanced: {', '.join(rep.enhancement.methods_applied)}",
                     width="stretch")
        else:
            e2.info("No enhancement was applied.")
        for n in rep.enhancement.notes:
            st.caption(f"• {n}")
        st.caption(rep.enhancement.limitation)
    elif rep.crop is not None:
        st.image(rep.crop, caption="Face crop (original)", width=220)
    for n in rep.notes:
        st.info(n)
    st.markdown("### Open-set recognition (original image)")
    C.candidate_scores(rep.original.open_set)
    C.decision_card(rep.original.decision, "Decision for the original image")
    if rep.enhanced is not None:
        st.markdown("### Enhanced image")
        C.candidate_scores(rep.enhanced.open_set)
        C.decision_card(rep.enhanced.decision, "Decision for the enhanced image")
        if rep.calibration_state == "READY" and not S.calibration_status().built_on_enhanced:
            st.caption("The calibration was built on original images, so the decision engine does not use a p-value "
                       "computed on the enhanced image.")
    if rep.total_ms is not None:
        st.caption(f"Total processing time {rep.total_ms:.0f} ms (details on the Resource monitoring page).")
    for w in rep.budget_warnings:
        st.caption(f"⚠ Resource budget: {w}")


def _render_single() -> None:
    file = _uploader("Query image", "rec")
    _sync_single(file, "rec_upload", dependents=("rec_report", "rec_report_key"))
    if st.session_state.get("rec_upload_error"):
        st.error(f"Upload rejected: {st.session_state['rec_upload_error']}")
    upload = st.session_state.get("rec_upload")
    if upload is None:
        st.caption("Upload a query image to begin.")
        return
    report: Optional[S.RecognitionReport] = st.session_state.get("rec_report")
    face_index = None
    if report is not None and len(report.faces) > 1:
        face_index = st.selectbox("Face to analyse", list(range(len(report.faces))), index=report.face_index or 0,
                                  format_func=lambda i: f"Face {i + 1} (detection confidence {report.faces[i].confidence:.2f})",
                                  key="rec_face")
    enhance = st.checkbox("Also run adaptive enhancement and analyse the enhanced crop separately", key="rec_enhance")
    mode = st.radio("Conformal calibration set", [POOLED, QUALITY], horizontal=True, key="rec_mode",
                    format_func=lambda m: "pooled (all samples)" if m == POOLED else "same quality category only")
    run_key = (upload.sha256, face_index, enhance, mode)
    already = st.session_state.get("rec_report_key") == run_key
    col_a, col_b = st.columns([1, 3])
    clicked = col_a.button("Analyse", key="rec_analyze", type="primary", disabled=already)
    rerun = col_b.button("Analyse again", key="rec_rerun") if already else False
    if already and not rerun:
        st.caption("These settings were already analysed; the result is shown below. Use 'Analyse again' to repeat.")
    if clicked or rerun:
        with st.status("Analysing: detection → quality → embedding → open-set → conformal → decision", expanded=False) as box:
            report = S.analyze_image(upload, face_index=face_index, enhance=enhance, conformal_mode=mode)
            box.update(label="Analysis failed" if report.error else "Analysis complete",
                       state="error" if report.error else "complete")
        st.session_state["rec_report"], st.session_state["rec_report_key"] = report, run_key
        st.rerun()  # redraw so the button shows as already analysed and face selection appears
    report = st.session_state.get("rec_report")
    if report is not None:
        _render_report(report, upload)


def _render_sequence() -> None:
    st.caption(f"Upload consecutive frames of ONE person, in order (up to {config.SEQUENTIAL['max_frames']} are used). "
               "Frames are treated as correlated evidence: p-values are never multiplied or pooled.")
    files = _uploader("Frames", "seq", multiple=True)
    _sync_multi(files, "seq_uploads")
    for e in st.session_state.get("seq_upload_errors", []):
        st.error(f"Upload rejected: {e}")
    uploads = st.session_state.get("seq_uploads") or []
    st.caption(f"{len(uploads)} valid frame(s) in memory.")
    if st.button("Run sequential session", key="seq_run", type="primary", disabled=not uploads):
        with st.status("Processing frames one at a time...", expanded=False) as box:
            st.session_state["seq_result"] = S.analyze_sequence(uploads, st.session_state.get("rec_mode", POOLED))
            box.update(label="Session finished", state="complete")
    res = st.session_state.get("seq_result")
    if res is None:
        return
    mgr, session, frames, err = res
    if err:
        st.error(err)
        return
    s = mgr.summary()
    st.markdown(f"**Frames processed:** {s['frames_processed']} of {len(uploads)} · **usable:** {s['usable_records']} · "
                f"**stop reason:** `{s['stop_reason']}` · **candidate consistency:** {s['candidate_consistency']}")
    st.dataframe([{"frame": f["frame_index"] + 1, "usable": f["usable"], "problem": f["invalid_reason"],
                   "similarity": f["similarity"], "p-value": f["p_value"], "quality": f["quality_category"],
                   "this frame alone": f["frame_decision_action"]} for f in s["frames"]], hide_index=True)
    C.decision_card(mgr.last_decision, "Session decision (from the accumulated evidence)")
    st.caption(s["correlation_caution"])
    for c in session.budget.changes:
        st.warning(f"Resource policy: {c}")


def render_recognition() -> None:
    st.title("Face recognition")
    C.prototype_banner()
    status, enr = S.calibration_status(), S.enrollment_summary()
    if not enr.exists or enr.error:
        st.warning("No usable enrollment gallery: every result will be INSUFFICIENT_DATA until people are enrolled.")
    C.calibration_status_box(status)
    if not status.usable:
        st.caption("Without a ready calibration there is no conformal p-value, so the decision engine cannot "
                   "ACCEPT or REJECT on evidence. It will ask for more evidence instead.")
    single, seq = st.tabs(["Single image", "Sequence of frames"])
    with single:
        _render_single()
    with seq:
        _render_sequence()
    C.privacy_footer()


# ============================================================== calibration
def render_calibration() -> None:
    st.title("Calibration")
    st.markdown(
        "Calibration measures how similar faces of people who are **not enrolled** look to the gallery. "
        "Those scores turn a query's similarity into a conformal p-value. Use a **separate set of people** who "
        "are neither enrolled nor in the final test set, captured under conditions comparable to real queries. "
        "No calibration records are ever generated automatically."
    )
    status = S.calibration_status()
    C.calibration_status_box(status)
    need = status.required_per_set
    if status.calibration is not None:
        c1, c2, c3 = st.columns(3)
        c1.metric("Calibration samples", status.n_samples)
        c2.metric("Calibration identities", status.n_identities)
        c3.metric("Needed per set", need)
        st.dataframe([{"quality category": c, "samples": status.counts_by_category.get(c, 0),
                       "enough for a category-specific p-value": "yes" if status.category_sufficient.get(c) else "no"}
                      for c in QUALITY_CATEGORIES] +
                     [{"quality category": "no category", "samples": status.counts_by_category.get("UNKNOWN", 0),
                       "enough for a category-specific p-value": "pooled only"}], hide_index=True)
        st.caption(f"With n samples the smallest possible p-value is 1/(n+1); {need} samples are needed before a p-value "
                   f"can reach alpha = {config.CONFORMAL['alpha']}. Quality categories and their thresholds must be fixed "
                   "before final testing.")
    else:
        st.caption(f"At least {need} samples are needed per calibration set.")

    st.subheader("Add calibration images (one non-enrolled person at a time)")
    identity = st.text_input("Pseudonymous calibration identity ID", key="cal_identity", max_chars=64,
                             help="For example stranger_001. Never a name of an enrolled person.")
    files = _uploader("Images of this person", "cal", multiple=True)
    _sync_multi(files, "cal_uploads")
    for e in st.session_state.get("cal_upload_errors", []):
        st.error(f"Upload rejected: {e}")
    uploads = st.session_state.get("cal_uploads") or []
    pending = st.session_state.setdefault("cal_pending", [])
    if st.button("Add to pending calibration samples", key="cal_add", disabled=not uploads):
        try:
            with st.spinner("Detecting faces and computing embeddings (kept in memory)..."):
                added, skipped = S.prepare_calibration_samples(identity, uploads, pending)
            pending.extend(added)
            st.session_state["cal_last"] = (f"Added {len(added)} sample(s) for '{identity.strip()}'.", skipped)
        except (ValueError, S.ModelUnavailable) as exc:
            st.session_state["cal_last"] = (f"Not added: {exc}", [])
    if st.session_state.get("cal_last"):
        msg, skipped = st.session_state["cal_last"]
        (st.error if msg.startswith("Not added") else st.success)(msg)
        for name, why in skipped:
            st.caption(f"Skipped {name}: {why}")
    if pending:
        per_id: dict = {}
        for p in pending:
            per_id[p.identity] = per_id.get(p.identity, 0) + 1
        st.markdown(f"**Pending (in memory, not saved): {len(pending)} sample(s) from {len(per_id)} identities.**")
        st.dataframe([{"identity": k, "samples": v} for k, v in per_id.items()], hide_index=True)

    test_text = st.text_area("Final test identity IDs (optional, comma or line separated) for the separation check",
                             key="cal_test_ids", height=80)
    test_ids = S.parse_identity_list(test_text)
    overwrite = st.checkbox("Replace the existing calibration file (the old one is moved to data/trash)",
                            key="cal_overwrite") if status.state != "MISSING" else False
    b1, b2, b3 = st.columns(3)
    if b1.button("Build and save from pending", key="cal_build", type="primary", disabled=not pending):
        with st.spinner("Scoring calibration samples against the gallery..."):
            out = S.build_calibration_from_uploads(pending, overwrite, test_ids)
        st.session_state["cal_result"] = out
        if out.ok:
            st.session_state["cal_pending"] = []
    if b2.button("Build and save from data/calibration folder", key="cal_build_folder"):
        with st.spinner("Reading data/calibration/<identity_id>/ images..."):
            st.session_state["cal_result"] = S.build_calibration_from_folder(overwrite, test_ids)
    if b3.button("Discard pending samples", key="cal_discard", disabled=not pending):
        st.session_state["cal_pending"] = []
    st.caption(f"Folder layout for the folder option: {config.CALIBRATION_DIR}\\<identity_id>\\<image files>. "
               "Each subfolder is one non-enrolled person.")
    out = st.session_state.get("cal_result")
    if out is not None:
        (st.success if out.ok else st.error)(out.message)
        if out.backup:
            st.caption(f"Previous calibration file moved to {out.backup}")
        for sid, why in out.skipped:
            st.caption(f"Skipped {sid}: {why}")
        for w in out.warnings:
            st.caption(f"⚠ {w}")

    st.subheader("Identity separation check")
    if st.button("Check separation", key="cal_check"):
        st.session_state["cal_separation"] = S.separation_report(S.calibration_status().calibration, test_ids)
    sep = st.session_state.get("cal_separation") or (out.separation if out is not None and out.ok else None)
    if sep:
        problems = sep["calibration_vs_enrolled_overlap"] or sep["calibration_vs_test_overlap"] or sep["test_vs_enrolled_overlap"]
        (st.error if problems else st.success)(
            "Overlap found between identity sets." if problems else "No overlapping identity IDs were found.")
        st.json(sep)
        st.caption("This check compares ID labels only. It cannot detect the same person stored under two different "
                   f"IDs. {sep['high_similarity_calibration_samples']} calibration sample(s) reach the provisional "
                   f"similarity threshold {sep['high_similarity_threshold']}; check them for possible overlap.")
    C.privacy_footer()


# ===================================================== decision explanation
def render_explanation() -> None:
    st.title("Decision explanation")
    st.info(C.P_VALUE_NOTE)
    report: Optional[S.RecognitionReport] = st.session_state.get("rec_report")
    seq = st.session_state.get("seq_result")
    shown = False
    if report is not None and report.original is not None:
        C.decision_card(report.original.decision, "Latest single-image decision (original image)")
        if report.enhanced is not None:
            C.decision_card(report.enhanced.decision, "Latest single-image decision (enhanced image)")
        shown = True
    if seq is not None and seq[0] is not None and seq[0].last_decision is not None:
        C.decision_card(seq[0].last_decision, "Latest sequential-session decision")
        shown = True
    if not shown:
        st.caption("No decision yet. Analyse an image on the Face recognition page.")
    st.subheader("The four actions")
    st.markdown(
        f"- **{ACCEPT}**: a valid candidate, similarity and margin above the provisional minimums, conformal p-value at "
        "or below alpha, and adequate image quality, all at once. The highest similarity alone is never enough.\n"
        f"- **{REJECT}**: either the evidence is consistent with an unknown person (good quality, low similarity, large "
        "p-value), or no retries are left and the policy fails closed. The second case is labelled *insufficient evidence*. "
        "Poor image quality alone never causes REJECT while retries remain.\n"
        f"- **{ENHANCE_AND_RETRY}**: image quality has a problem the enhancement methods may address. Enhancement may "
        "not improve recognition.\n"
        f"- **{CAPTURE_ANOTHER_FRAME}**: evidence is missing, inconclusive or conflicting, or quality is too low to rely on."
    )
    st.subheader("Active decision policy (all values provisional)")
    pol = DecisionPolicy.from_config().to_dict()
    st.dataframe([{"setting": k, "value": str(v), "status": config.DECISION_POLICY_STATUS.get(k, config.DECISION_POLICY_STATUS.get(
        "conformal_alpha (CONFORMAL['alpha'])") if k == "conformal_alpha" else "")} for k, v in pol.items()], hide_index=True)


# ===================================================== resource monitoring
def render_resources() -> None:
    st.title("Resource monitoring")
    st.caption("Values below are actual measurements on this computer unless marked otherwise. Timings vary between runs.")
    info = device_info()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Execution device", info["effective_device"])
    c2.metric("CUDA available", "yes" if info["cuda_available"] else "no")
    c3.metric("PyTorch CPU threads", info["torch_num_threads"] or "n/a")
    c4.metric("Logical / physical CPUs", f"{info['logical_cpus']} / {info['physical_cpus'] or 'n/a'}")
    with st.expander("Full device information"):
        st.json(info)
    C.energy_box()

    st.subheader("Models")
    status = S.model_status()
    if status["load_records"]:
        st.dataframe([{"model": k, "load time ms (measured once)": round(v.get("load_ms") or 0, 1),
                       "parameters": v.get("parameter_count"), "device": v.get("device")}
                      for k, v in status["load_records"].items()], hide_index=True)
    else:
        st.caption("Models are not loaded yet. They load on first use and are then reused.")
        if st.button("Load models now", key="res_load"):
            with st.spinner("Loading MTCNN and FaceNet..."):
                try:
                    S.get_models()
                    st.success("Models loaded.")
                except S.ModelUnavailable as exc:
                    st.error(str(exc))

    st.subheader("Latest analysis (measured)")
    report = st.session_state.get("rec_report")
    if report is not None and report.stages:
        C.stage_table(report.stages)
        for w in report.budget_warnings:
            st.warning(w)
    else:
        st.caption("No analysis in this session yet.")
    st.subheader("Resource policy (provisional; never changes thresholds or calibration)")
    st.dataframe([{"setting": k, "value": str(v)} for k, v in ResourcePolicy.from_config().to_dict().items()], hide_index=True)
    st.subheader("Recent logged measurements")
    rows = S.read_history()["resources"][:20]
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.caption("No resource measurements logged yet.")


# ========================================================= decision history
def render_history() -> None:
    st.title("Decision history")
    st.caption("Summaries from the local logs. The logs never contain face images, embeddings or file names, and "
               "candidate labels are not logged by default.")
    hist = S.read_history()
    st.subheader(f"Decisions ({len(hist['decisions'])})")
    if hist["decisions"]:
        st.dataframe(hist["decisions"], hide_index=True)
    else:
        st.caption("No decisions logged yet.")
    st.subheader(f"Sequential sessions ({len(hist['sessions'])})")
    if hist["sessions"]:
        st.dataframe(hist["sessions"], hide_index=True)
    else:
        st.caption("No sessions logged yet.")


# ===================================================== local data & privacy
def render_local_data() -> None:
    st.title("Local data and privacy")
    st.markdown(
        "- All processing runs on this computer; the app makes no cloud API calls and Streamlit usage statistics are "
        "turned off in `.streamlit/config.toml`.\n"
        "- Uploaded images stay in application memory and are never written to disk.\n"
        "- Saved files: enrollment embeddings and labels, calibration scores, and summary logs.\n"
        "- No legal or regulatory compliance is claimed; check the rules that apply to you before collecting face data."
    )
    st.dataframe(S.local_data_inventory(), hide_index=True)
    st.subheader("Application memory")
    if st.button("Clear uploaded images and results from memory", key="data_clear_memory"):
        clear_memory()
        st.success("Uploaded images, embeddings in memory and results were cleared.")
    st.subheader("Remove a local data file")
    st.caption(f"The file is MOVED to {config.TRASH_DIR}, so it can be restored by moving it back. "
               "Removing the gallery or calibration changes what the recogniser can do.")
    item = st.selectbox("File", sorted(S.DELETABLE), key="data_item", format_func=lambda s: s.replace("_", " "))
    word = st.text_input(f"Type {config.UI['confirm_word']} to confirm", key="data_confirm")
    if st.button("Move to trash", key="data_trash"):
        try:
            target = S.move_to_trash(item, word)
            st.success(f"Moved to {target}.")
        except (S.ConfirmationRequired, FileNotFoundError, ValueError) as exc:
            st.error(str(exc))


# ============================================================ AI restoration
def _png_bytes(rgb) -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def _side_by_side(a, b):
    """Original and restored next to each other at the restored size (display and download only)."""
    import numpy as np
    from PIL import Image

    h, w = b.shape[:2]
    left = np.asarray(Image.fromarray(a).resize((w, h), Image.BICUBIC))
    return np.hstack([left, b])


def _fmt_num(v, d=1) -> str:
    return "not available" if v is None else f"{v:.{d}f}"


_OPEN_SET_TEXT = {
    "KNOWN_CANDIDATE": "Known candidate (provisional)",
    "UNKNOWN_CANDIDATE": "Unknown person (provisional)",
    "INSUFFICIENT_DATA": "Insufficient data",
}
_RST_KEYS = ("rst_upload", "rst_upload_sig", "rst_upload_error", "rst_result", "rst_key", "rst_detect")


def _num(v, d=3) -> str:
    return "not available" if v is None else f"{v:.{d}f}"


def _rst_uploader():
    """Same validation path as every other page (`_sync_single`); only the widget is restyled and resettable."""
    nonce = (st.session_state.setdefault("uploader_nonce", 0), st.session_state.setdefault("rst_nonce", 0))
    return st.file_uploader(
        "Drag and drop a face image here, or browse", type=list(config.UI["allowed_extensions"]),
        key=f"rst_widget_{nonce[0]}_{nonce[1]}",
        help=f"JPG, JPEG or PNG, up to {config.UI['max_upload_mb']} MB. Kept in memory only.")


def _rst_reset() -> None:
    for k in _RST_KEYS:
        st.session_state.pop(k, None)
    st.session_state["rst_nonce"] = st.session_state.get("rst_nonce", 0) + 1


def _rst_steps(upload, result, detect, running: bool = False) -> list:
    """Pipeline status derived only from what the backend has actually returned."""
    rr = result.restoration if result is not None else None
    uploaded = ("Image uploaded", "done", f"{upload.width} x {upload.height} px") if upload else ("Image uploaded", "pending", "waiting for upload")
    if rr is not None and rr.faces_found > 0:
        face = ("Face detected", "done", f"{rr.faces_found} face(s) found")
    elif rr is not None and rr.faces_found == 0 and not rr.ok:
        face = ("Face detected", "fail", "no face found")
    elif detect is not None and detect[0] == (upload.sha256 if upload else None):
        n, err = detect[1], detect[2]
        face = ("Face detected", "fail", err or "no face found") if err or n == 0 else ("Face detected", "done", f"{n} face(s) found")
    else:
        face = ("Face detected", "pending", "not run yet")
    quality = (("Quality analyzed", "done", "face crop assessed") if rr is not None and rr.ok and rr.quality_before is not None
               else ("Quality analyzed", "pending", "not run yet"))
    if rr is not None and rr.ok:
        proc = ("AI restoration processing", "done", f"{rr.processing_ms:.0f} ms" if rr.processing_ms is not None else "finished")
    elif result is not None and result.error:
        proc = ("AI restoration processing", "fail", "did not succeed")
    elif running:
        proc = ("AI restoration processing", "run", "running")
    else:
        proc = ("AI restoration processing", "pending", "not run yet")
    done = (("Restoration completed", "done", "restored image ready") if result is not None and not result.error
            else ("Restoration completed", "fail", "not completed") if result is not None
            else ("Restoration completed", "pending", "not completed"))
    return [uploaded, face, quality, proc, done]


def _rst_comparison(upload, result) -> None:
    ratio = upload.width / upload.height
    left, mid, right = st.columns([10, 1.4, 10], vertical_alignment="center")
    with left.container(border=True):
        st.markdown(T.card_open("Original image") + "</div>", unsafe_allow_html=True)
        st.image(upload.rgb, width="stretch")
        st.caption(f"Resolution: {upload.width} x {upload.height} px (unchanged)")
    mid.markdown("<div class='arrow'><span>&rarr;</span></div>", unsafe_allow_html=True)
    with right.container(border=True):
        st.markdown(T.card_open("AI restored image") + "</div>", unsafe_allow_html=True)
        rr = result.restoration if result is not None and not result.error else None
        if rr is not None:
            st.image(rr.restored, width="stretch")
            st.caption(f"Resolution: {rr.restored_size[0]} x {rr.restored_size[1]} px")
        elif result is not None:
            st.markdown(T.image_frame_empty("Restoration did not produce an image.", ratio, "&#9888;"), unsafe_allow_html=True)
            st.caption("No restored image because none was produced.")
        else:
            st.markdown(T.image_frame_empty("Press Enhance Image to produce the restored image.", ratio), unsafe_allow_html=True)
            st.caption("Not restored yet.")


def _rst_metrics(rr) -> None:
    qb, qa = rr.quality_before, rr.quality_after
    st.markdown("### Image quality metrics")
    st.caption("Measured on the face crop by the existing quality module. Values are shown as measured, with no derived improvement score.")
    def v(q, name, d=1):
        return _fmt_num(getattr(q, name) if q else None, d)
    def frac(q, name):
        x = getattr(q, name) if q else None
        return None if x is None else x / 255.0
    cards = [
        T.metric_card("Blur score (Laplacian variance)", v(qb, "blur_score"), v(qa, "blur_score")),
        T.metric_card("Brightness (0-255)", v(qb, "brightness"), v(qa, "brightness"), frac(qb, "brightness"), frac(qa, "brightness")),
        T.metric_card("Contrast (grey-level std)", v(qb, "contrast"), v(qa, "contrast")),
        T.metric_card("Resolution", f"{rr.original_size[0]} x {rr.original_size[1]}", f"{rr.restored_size[0]} x {rr.restored_size[1]}"),
        T.metric_card("Processing time", f"{rr.processing_ms:.0f} ms", f"{rr.model_ms:.0f} ms",
                      before_label="Restoration", after_label="Model inference"),
    ]
    cols = st.columns(len(cards))
    for c, html_ in zip(cols, cards):
        c.markdown(html_, unsafe_allow_html=True)
    if qb is not None and qa is not None:
        st.caption(f"Quality category (heuristic, not validated): original {qb.category}, restored {qa.category}. "
                   f"Face crop: {qb.width} x {qb.height} px, restored {qa.width} x {qa.height} px. "
                   "A higher blur score means more edge energy. GFPGAN can raise it by generating texture, so it does "
                   "not prove that real detail was recovered.")
    st.markdown("#### Processing and resources")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Restoration time", f"{rr.processing_ms:.0f} ms")
    m2.metric("Model inference", f"{rr.model_ms:.0f} ms")
    m3.metric("Process CPU", "n/a" if rr.cpu_percent is None else f"{rr.cpu_percent:.0f} % (100 = 1 core)")
    m4.metric("Memory change", "n/a" if rr.memory_delta_mb is None else f"{rr.memory_delta_mb:+.0f} MB")
    st.caption(f"Execution provider: {rr.provider}. "
               + (f"Model load took {rr.model_load_ms:.0f} ms (first use only). " if rr.model_load_ms else "")
               + (f"Process memory now {rr.memory_rss_mb:.0f} MB. " if rr.memory_rss_mb else "")
               + "Energy use is not measured.")


def _rst_recognition_card(title: str, ev, can_grant: bool, advisory: str) -> None:
    from html import escape

    with st.container(border=True):
        st.markdown(T.card_open(title) + "</div>", unsafe_allow_html=True)
        if ev is None:
            st.info("No recognition result is available for this image.")
            return
        dec, os_ = ev.decision, ev.open_set
        cand = os_.best_candidate
        if dec.action == ACCEPT and can_grant:
            ident = escape(str(dec.candidate))
        elif cand:
            ident = f"none granted<br><small>closest enrolled: {escape(str(cand))} (not an identification)</small>"
        else:
            ident = "none"
        rows = [
            ("Decision-engine outcome", T.pill(dec.action)),
            ("Recognition status", escape(_OPEN_SET_TEXT.get(os_.outcome, str(os_.outcome)))),
            ("Matched identity", ident),
            ("Cosine similarity (not a probability)", _num(dec.similarity)),
            ("Conformal p-value (not P(genuine))", _num(dec.p_value, 4)),
        ]
        st.markdown(f"<div class='card'>{T.kv(rows)}</div>", unsafe_allow_html=True)
        st.caption(advisory)
        with st.expander("Candidate scores and decision details"):
            C.candidate_scores(os_)
            C.decision_card(dec, "Decision", show_trace=False)


def _rst_recognition(cmp) -> None:
    st.markdown("### Recognition comparison")
    st.error("Restored facial details are generated by AI and are never proof of identity. Only the decision for the "
             "ORIGINAL image can grant an identity. The restored result is shown for comparison only.")
    st.caption("Similarity is a cosine score between FaceNet embeddings. A higher similarity is not proof of identity. "
               "The conformal p-value only says how the score compares with unknown people in the calibration set.")
    if cmp.embedding_similarity is not None:
        st.caption(f"FaceNet similarity between the original and the restored face: {cmp.embedding_similarity:.3f}. "
                   "A low value means restoration changed how the face looks to the recognition model.")
    for n in cmp.notes:
        st.warning(n)
    r1, r2 = st.columns(2)
    with r1:
        _rst_recognition_card("Recognition using original image", cmp.original, True, "")
    with r2:
        _rst_recognition_card("Recognition using restored image (advisory)", cmp.restored, False,
                              "The decision engine treats the restored image as processed evidence, so it does not use "
                              "the conformal p-value calibrated on original images and cannot ACCEPT from it.")


def _render_restoration_results(cmp: "S.RestorationComparison", upload) -> None:
    """Everything below the comparison cards. Uses only the backend result object."""
    if cmp.error:
        st.error(f"Restoration did not succeed: {cmp.error}")
        return
    rr = cmp.restoration
    st.warning(rr.limitation)
    for n in rr.notes:
        st.info(n)
    _rst_metrics(rr)
    with st.expander("More views and downloads"):
        side = _side_by_side(upload.rgb, rr.restored)
        st.image(side, caption="Left: original (resized only for display). Right: AI-restored.", width="stretch")
        st.download_button("Download side-by-side (PNG)", _png_bytes(side), file_name="comparison.png",
                           mime="image/png", key="rst_dl_cmp")
        if rr.original_face is not None and rr.restored_face_crop is not None:
            f1, f2 = st.columns(2)
            f1.image(rr.original_face, caption="Original face crop", width=240)
            f2.image(rr.restored_face_crop, caption="Restored face crop", width=240)
    _rst_recognition(cmp)


def render_restoration() -> None:
    from modules import face_restoration as FR

    T.page_header("AI Face Restoration", "Intelligent facial image enhancement for improved visual quality and recognition analysis.")
    C.prototype_banner()
    st.caption("Uses a pretrained GFPGAN v1.4 model. The original image is never changed or stored. Processing stays on this computer.")
    if not FR.model_available():
        st.error(FR.setup_instructions())

    # ---- upload
    up_col, info_col = st.columns([3, 2])
    with up_col:
        file = _rst_uploader()
        st.caption("Supported formats: JPG, JPEG, PNG. Use a clear photo with one visible face. The file is validated and kept in memory only.")
    _sync_single(file, "rst_upload", dependents=("rst_result", "rst_key", "rst_detect"))
    if st.session_state.get("rst_upload_error"):
        st.error(f"Upload rejected: {st.session_state['rst_upload_error']}")
    upload = st.session_state.get("rst_upload")
    with info_col:
        if upload is None:
            st.markdown(T.image_frame_empty("No image uploaded yet", 1.3, "&#128247;"), unsafe_allow_html=True)
        else:
            from html import escape
            st.image(upload.rgb, width="stretch")
            st.markdown("<div class='card'>" + T.kv([
                ("File", escape(upload.name)), ("Resolution", f"{upload.width} x {upload.height} px"),
                ("Format", escape(str(upload.image_format))), ("Size", f"{upload.size_bytes / 1024:.0f} KB")]) + "</div>",
                unsafe_allow_html=True)
    if upload is None:
        st.markdown("<div class='card' style='margin-top:1rem'>Upload a face image to begin. The status tracker, "
                    "before-and-after comparison, quality metrics and recognition cards appear here.</div>", unsafe_allow_html=True)
        C.privacy_footer()
        return

    # ---- actions
    mode = st.radio("Conformal calibration set", [POOLED, QUALITY], horizontal=True, key="rst_mode",
                    format_func=lambda m: "pooled (all samples)" if m == POOLED else "same quality category only")
    key = (upload.sha256, mode)
    result = st.session_state.get("rst_result")
    if st.session_state.get("rst_key") != key:
        result = None
    already = result is not None and not result.error
    b1, b2, b3, b4 = st.columns(4)
    analyze = b1.button("Analyze Image", key="rst_analyze", icon=":material/search:", width="stretch",
                        help="Detect faces in the uploaded image without restoring it.")
    run = b2.button("Enhance Image", key="rst_run", type="primary", icon=":material/auto_fix_high:", width="stretch",
                    disabled=not FR.model_available() or already,
                    help="Restore the face and compare recognition before and after." if not already
                    else "This image is already restored. Use Reset to start over.")
    dl_slot = b3.empty()
    if b4.button("Reset", key="rst_reset", icon=":material/restart_alt:", width="stretch",
                 help="Remove the image and all results from memory."):
        _rst_reset()
        st.rerun()

    if analyze:
        with st.spinner("Detecting faces..."):
            faces, err = S.detect_preview(upload)
        st.session_state["rst_detect"] = (upload.sha256, len(faces), err)
    detect = st.session_state.get("rst_detect")

    st.markdown("### Restoration status")
    steps_slot = st.empty()
    with steps_slot.container():
        T.stepper(_rst_steps(upload, result, detect))
    if analyze:
        n, err = st.session_state["rst_detect"][1:]
        if err:
            st.error(f"Face analysis failed: {err}")
        elif n == 0:
            st.warning("No face was detected in this image.")
        else:
            st.success(f"{n} face(s) detected.")

    if run:
        with steps_slot.container():
            T.stepper(_rst_steps(upload, result, detect, running=True))
        with st.status("Restoring: detect face, assess quality, restore, compare recognition", expanded=False) as box:
            result = S.restoration_comparison(upload, conformal_mode=mode)
            box.update(label="Restoration failed" if result.error else "Restoration complete",
                       state="error" if result.error else "complete")
        st.session_state["rst_result"], st.session_state["rst_key"] = result, key
        with steps_slot.container():
            T.stepper(_rst_steps(upload, result, detect))
        if result.error:
            st.error(f"Restoration did not succeed: {result.error}")
        else:
            st.success("Restoration completed.")

    ok = result is not None and not result.error
    if ok:
        dl_slot.download_button("Download Restored Image", _png_bytes(result.restoration.restored),
                                file_name="restored_face.png", mime="image/png", key="rst_dl",
                                icon=":material/download:", width="stretch")
    else:
        dl_slot.button("Download Restored Image", key="rst_dl_off", icon=":material/download:", width="stretch",
                       disabled=True, help="Available after a successful restoration.")

    st.markdown("### Original vs restored")
    _rst_comparison(upload, result)
    if result is not None:
        _render_restoration_results(result, upload)
    C.privacy_footer()



RENDERERS = {
    "Home": render_home,
    "Face enrollment": render_enrollment,
    "Face recognition": render_recognition,
    "AI Face Restoration": render_restoration,
    "Calibration": render_calibration,
    "Decision explanation": render_explanation,
    "Resource monitoring": render_resources,
    "Decision history": render_history,
    "Local data and privacy": render_local_data,
}
