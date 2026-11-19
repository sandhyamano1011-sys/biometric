"""Reusable Streamlit display components.

Colours are never the only signal: every action also has a text label and a symbol, and the
palette keeps text contrast high on the light theme.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import streamlit as st

import config
from modules.decision_engine import ACCEPT, CAPTURE_ANOTHER_FRAME, ENHANCE_AND_RETRY, REJECT, DecisionResult
from modules.image_quality import QualityResult
from modules.resource_monitor import StageMeasurement

PROTOTYPE_NOTICE = (
    "Research prototype, not a production biometric security system. Thresholds are provisional and not "
    "validated, results can be wrong, and nothing here has been checked against any legal or regulatory standard."
)
P_VALUE_NOTE = (
    "The conformal p-value is NOT the probability that the person is genuine. A small value only means the face "
    "is more similar to the gallery than most unknown people in the calibration set. It does not prove identity."
)

_ACTION_STYLE = {
    ACCEPT: ("#1b5e20", "#e8f5e9", "✔", "ACCEPT: all acceptance criteria were met (provisional)."),
    REJECT: ("#8e1b1b", "#fdecea", "✖", "REJECT: no identity is granted."),
    ENHANCE_AND_RETRY: ("#7a4b00", "#fff4e0", "↻", "ENHANCE_AND_RETRY: try the enhanced image."),
    CAPTURE_ANOTHER_FRAME: ("#0d3c6e", "#e7f0fa", "⧉", "CAPTURE_ANOTHER_FRAME: more or better evidence is needed."),
}


def prototype_banner() -> None:
    st.info(PROTOTYPE_NOTICE, icon="ℹ️")


def action_badge(action: str) -> None:
    fg, bg, sym, text = _ACTION_STYLE.get(action, ("#222", "#eee", "?", action))
    st.markdown(
        f"<div role='status' aria-label='Decision {action}' style='border-left:6px solid {fg};background:{bg};"
        f"color:{fg};padding:0.7rem 1rem;border-radius:4px;font-size:1.15rem;font-weight:600'>"
        f"{sym} {text}</div>",
        unsafe_allow_html=True,  # static text built from the four fixed actions only
    )


def _fmt(v: Optional[float], digits: int = 4) -> str:
    return "not available" if v is None else f"{v:.{digits}f}"


def quality_table(q: Optional[QualityResult]) -> None:
    if q is None:
        st.warning("No image-quality assessment is available.")
        return
    if not q.ok:
        st.error(f"Image quality could not be assessed: {q.error}")
        return
    rows = [
        {"measurement": "Overall category (heuristic, not validated)", "value": q.category, "status": ""},
        {"measurement": "Blur: Laplacian variance (higher = sharper)", "value": _fmt(q.blur_score, 1), "status": q.blur_status},
        {"measurement": "Brightness: mean grey level 0-255", "value": _fmt(q.brightness, 1),
         "status": f"{q.brightness_status} ({q.brightness_level})"},
        {"measurement": "Contrast: grey-level standard deviation", "value": _fmt(q.contrast, 1), "status": q.contrast_status},
        {"measurement": "Face crop size (pixels)", "value": f"{q.width} x {q.height}", "status": q.resolution_status},
    ]
    st.dataframe(rows, hide_index=True)
    for w in q.warnings:
        st.caption(f"⚠ {w}")


def decision_card(dec: Optional[DecisionResult], title: str = "Decision", show_trace: bool = True) -> None:
    """Candidate, similarity, p-value, quality, action and full explanation for one decision."""
    st.subheader(title)
    if dec is None:
        st.warning("No decision is available.")
        return
    action_badge(dec.action)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Candidate identity", dec.candidate if dec.candidate else "none")
    c2.metric("Best cosine similarity", _fmt(dec.similarity, 3))
    c3.metric("Conformal p-value", _fmt(dec.p_value, 4))
    c4.metric("Image quality", dec.quality_category or "not available")
    if dec.candidate and dec.action != ACCEPT:
        st.caption("The candidate is only the closest enrolled identity. It is not an identification "
                   "unless the action is ACCEPT, and even then the result is provisional.")
    st.markdown(f"**Evidence status:** `{dec.evidence_status}`  ·  **Reason code:** `{dec.reason_code}`")
    st.markdown(f"**Why:** {dec.reason}")
    st.markdown(f"**Recommended next step:** {dec.recommended_next_action}")
    if dec.action == REJECT and not dec.rejected_for_unknown_person_evidence:
        st.warning("This REJECT is a fail-closed outcome because evidence was insufficient. It is NOT a finding "
                   "that the person is unknown.")
    if dec.p_value is not None or dec.n_calibration:
        st.caption(f"{P_VALUE_NOTE} (Calibration samples used: {dec.n_calibration}, mode: {dec.conformal_mode}.)")
    for w in dec.warnings:
        st.caption(f"⚠ {w}")
    if dec.suggested_enhancements:
        st.caption(f"Enhancement methods that may address the quality problems: {', '.join(dec.suggested_enhancements)}. "
                   "Enhancement may not improve recognition.")
    if dec.unaddressable_problems:
        st.caption(f"Problems enhancement cannot fix: {'; '.join(dec.unaddressable_problems)}.")
    if show_trace:
        with st.expander("Decision checks performed (audit trail)"):
            for t in dec.trace:
                st.markdown(f"- {t}")
            st.caption(f"Policy version {dec.policy.get('policy_version')}. All policy values are provisional.")


def candidate_scores(open_set: Any) -> None:
    cands = getattr(open_set, "candidates", None) or []
    if not cands:
        st.caption(getattr(open_set, "reason", "") or "No candidate scores.")
        return
    st.dataframe([{"enrolled identity": c.label, "best cosine similarity": round(c.score, 4), "enrolled samples": c.num_samples}
                  for c in cands], hide_index=True)
    st.caption(f"Open-set outcome: {open_set.outcome} (provisional threshold {open_set.threshold}, not validated).")


def stage_table(stages: Iterable[StageMeasurement]) -> None:
    rows: List[Dict[str, Any]] = []
    for s in stages:
        rows.append({
            "stage": s.name,
            "latency ms": None if s.latency_ms is None else round(s.latency_ms, 1),
            "process CPU % (100 = 1 core)": None if s.process_cpu_percent is None else round(s.process_cpu_percent),
            "CPU reliable": "yes" if s.cpu_reliable else "no (stage too short)",
            "system CPU % (all programs)": None if s.system_cpu_percent is None else round(s.system_cpu_percent),
            "process memory MB": None if s.process_rss_mb is None else round(s.process_rss_mb),
        })
    if rows:
        st.dataframe(rows, hide_index=True)
    else:
        st.caption("No measurements yet.")


def calibration_status_box(status: Any) -> None:
    kind = {"READY": st.success, "INSUFFICIENT": st.warning, "STALE": st.warning,
            "NO_ENROLLMENT": st.warning, "INVALID": st.error, "MISSING": st.info}.get(status.state, st.info)
    kind(f"Calibration status: {status.state}. {status.message}")


def energy_box() -> None:
    st.warning("Energy: NOT MEASURED. No power meter or supported OS power interface is connected. Latency, CPU "
               "percentage and memory are not energy, and no wattage is estimated.", icon="⚡")


def privacy_footer() -> None:
    st.caption(f"All processing runs on this computer. Local data folder: {config.DATA_DIR}")
