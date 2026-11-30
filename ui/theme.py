"""Premium dark visual theme: CSS injection and small HTML building blocks.

Presentation only. Nothing here computes a result. Every value shown by the helpers is passed in by the
caller from real backend output, and user-controlled text is HTML-escaped before it is placed in markup.
"""
from __future__ import annotations

from html import escape
from typing import Optional

import streamlit as st

# label shown in the sidebar for each existing page (the page names themselves are unchanged)
NAV_LABELS = {
    "Home": ":material/dashboard: Dashboard",
    "Face enrollment": ":material/person_add: Face Enrollment",
    "Face recognition": ":material/face: Face Recognition",
    "AI Face Restoration": ":material/auto_fix_high: AI Face Restoration",
    "Calibration": ":material/tune: Calibration",
    "Decision explanation": ":material/account_tree: Decision Engine",
    "Resource monitoring": ":material/monitoring: Resource Monitoring",
    "Decision history": ":material/history: History",
    "Local data and privacy": ":material/shield_lock: Local Data & Privacy",
}


def nav_label(page: str) -> str:
    return NAV_LABELS.get(page, page)


_CSS = """
<style>
:root{
  --bg0:#080c1c; --bg1:#0e1430; --card:rgba(255,255,255,.045); --card-b:rgba(255,255,255,.10);
  --txt:#e8ebf8; --mut:#9aa3c7; --blue:#3ea6ff; --violet:#8b5cf6; --ok:#34d399; --warn:#fbbf24; --err:#f87171;
  --grad:linear-gradient(135deg,#8b5cf6 0%,#3ea6ff 100%);
}
.stApp{background:radial-gradient(1200px 600px at 12% -10%,rgba(139,92,246,.18),transparent 60%),
  radial-gradient(1000px 500px at 100% 0%,rgba(62,166,255,.14),transparent 55%),linear-gradient(180deg,var(--bg0),var(--bg1));}
.block-container{padding-top:2rem;max-width:1280px}
h1,h2,h3,h4{letter-spacing:-.01em}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0b1128,#0d1533);border-right:1px solid var(--card-b)}
[data-testid="stSidebar"] [role="radiogroup"]{gap:.15rem}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:.5rem .75rem;border-radius:10px;border:1px solid transparent;
  transition:background .15s,border-color .15s;width:100%}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:rgba(139,92,246,.12)}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){
  background:linear-gradient(135deg,rgba(139,92,246,.28),rgba(62,166,255,.20));border-color:rgba(139,92,246,.55);
  box-shadow:0 0 14px rgba(139,92,246,.25)}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child{display:none}
.brand{display:flex;gap:.7rem;align-items:center;padding:.4rem .2rem 1rem}
.brand .logo{width:42px;height:42px;border-radius:12px;background:var(--grad);display:flex;align-items:center;
  justify-content:center;font-size:1.3rem;box-shadow:0 0 18px rgba(139,92,246,.55)}
.brand .name{font-weight:700;line-height:1.15;color:var(--txt)}
.brand .sub{font-size:.72rem;color:var(--mut)}
.page-head-unused{display:flex;gap:1rem;align-items:center;margin-bottom:1rem}
.page-head .ico{width:54px;height:54px;border-radius:16px;background:var(--grad);display:flex;align-items:center;
  justify-content:center;box-shadow:0 0 22px rgba(139,92,246,.45);flex:none}
.page-head .ico svg{width:30px;height:30px;fill:#fff}
.page-head h1{margin:0;padding:0;font-size:2rem;line-height:1.15;
  background:var(--grad);-webkit-background-clip:text;background-clip:text;color:transparent}
.page-head p{margin:.2rem 0 0;color:var(--mut)}
.card{background:var(--card);border:1px solid var(--card-b);border-radius:16px;padding:1rem 1.1rem;
  backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);transition:border-color .2s,box-shadow .2s,transform .2s}
.card:hover{border-color:rgba(139,92,246,.55);box-shadow:0 0 18px rgba(139,92,246,.18)}
.card h4{margin:0 0 .5rem;font-size:.95rem;color:var(--mut);font-weight:600;text-transform:uppercase;letter-spacing:.06em}
.imgframe{width:100%;aspect-ratio:var(--ar,1/1);border-radius:12px;overflow:hidden;background:rgba(0,0,0,.35);
  display:flex;align-items:center;justify-content:center;border:1px solid var(--card-b)}
.imgframe.empty{border-style:dashed;color:var(--mut);text-align:center;padding:1rem;flex-direction:column;gap:.4rem}
.cap{color:var(--mut);font-size:.85rem;margin-top:.5rem}
.arrow{display:flex;align-items:center;justify-content:center;height:100%;min-height:60px}
.arrow span{width:46px;height:46px;border-radius:50%;background:var(--grad);display:flex;align-items:center;
  justify-content:center;font-size:1.4rem;color:#fff;box-shadow:0 0 18px rgba(62,166,255,.5)}
.steps{display:flex;gap:.6rem;flex-wrap:wrap}
.step{flex:1 1 150px;display:flex;gap:.6rem;align-items:center;padding:.65rem .8rem;border-radius:12px;
  background:var(--card);border:1px solid var(--card-b);font-size:.88rem}
.step .dot{width:26px;height:26px;border-radius:50%;display:flex;align-items:center;justify-content:center;
  font-size:.8rem;font-weight:700;flex:none;background:rgba(255,255,255,.08);color:var(--mut)}
.step.done{border-color:rgba(52,211,153,.5)} .step.done .dot{background:var(--ok);color:#052e1f}
.step.fail{border-color:rgba(248,113,113,.6)} .step.fail .dot{background:var(--err);color:#3b0a0a}
.step.run{border-color:var(--blue);box-shadow:0 0 12px rgba(62,166,255,.3)} .step.run .dot{background:var(--blue);color:#04203a}
.step.skip .dot{background:rgba(251,191,36,.2);color:var(--warn)}
.step .lbl{color:var(--txt)} .step .st{display:block;color:var(--mut);font-size:.74rem}
.mname{color:var(--mut);font-size:.8rem;text-transform:uppercase;letter-spacing:.06em}
.mrow{display:flex;justify-content:space-between;gap:.5rem;margin-top:.45rem}
.mrow div{flex:1}
.mrow small{display:block;color:var(--mut);font-size:.72rem}
.mrow b{font-size:1.25rem;color:var(--txt)}
.bar{height:6px;border-radius:4px;background:rgba(255,255,255,.1);margin-top:.35rem;overflow:hidden}
.bar i{display:block;height:100%;background:var(--grad)}
.pill{display:inline-block;padding:.2rem .7rem;border-radius:999px;font-weight:700;font-size:.82rem;border:1px solid}
.pill.ACCEPT{color:var(--ok);border-color:var(--ok);background:rgba(52,211,153,.12)}
.pill.REJECT{color:var(--err);border-color:var(--err);background:rgba(248,113,113,.12)}
.pill.ENHANCE_AND_RETRY,.pill.CAPTURE_ANOTHER_FRAME,.pill.none{color:var(--warn);border-color:var(--warn);background:rgba(251,191,36,.10)}
.kv{display:flex;justify-content:space-between;gap:1rem;padding:.4rem 0;border-bottom:1px solid rgba(255,255,255,.06);font-size:.92rem}
.kv:last-child{border-bottom:0} .kv span:first-child{color:var(--mut)} .kv span:last-child{text-align:right;font-weight:600}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:16px;background:var(--card);border-color:var(--card-b)}
.stButton>button,.stDownloadButton>button{border-radius:10px;border:1px solid var(--card-b);transition:all .15s}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--violet);box-shadow:0 0 14px rgba(139,92,246,.35);transform:translateY(-1px)}
.stButton>button[kind="primary"]{background:var(--grad);border:0;color:#fff}
[data-testid="stFileUploader"] section{border:2px dashed rgba(139,92,246,.55);border-radius:16px;background:rgba(139,92,246,.06);padding:1.2rem}
[data-testid="stFileUploader"] section:hover{border-color:var(--blue);background:rgba(62,166,255,.07)}
[data-testid="stMetric"]{background:var(--card);border:1px solid var(--card-b);border-radius:14px;padding:.7rem .9rem}
[data-testid="stDataFrame"]{border-radius:12px;overflow:hidden}
[data-testid="stAlert"]{border-radius:12px}
@media (max-width:1100px){
  .block-container{padding-left:1.2rem;padding-right:1.2rem}
  .page-head h1{font-size:1.6rem}
}
@media (max-width:900px){
  .arrow{min-height:36px;transform:rotate(90deg)}
  .step{flex:1 1 45%}
}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def sidebar_brand() -> None:
    st.markdown(
        "<div class='brand'><div class='logo'>&#129504;</div><div><div class='name'>Edge Face Recognition</div>"
        "<div class='sub'>Uncertainty-gated, quality-aware</div></div></div>", unsafe_allow_html=True)


def page_header(title: str, subtitle: str, icon: str = "auto_fix_high") -> None:
    st.title(f":material/{icon}: {title}")
    st.markdown(f"<p style='color:var(--mut);margin-top:-.4rem'>{escape(subtitle)}</p>", unsafe_allow_html=True)

def card_open(title: str) -> str:
    return f"<div class='card'><h4>{escape(title)}</h4>"


def image_frame_empty(message: str, aspect: float = 1.0, icon: str = "&#9203;") -> str:
    return (f"<div class='imgframe empty' style='--ar:{aspect:.4f}'><div style='font-size:2rem'>{icon}</div>"
            f"<div>{escape(message)}</div></div>")


def stepper(steps: list) -> None:
    """steps: list of (label, state, detail); state in done|fail|skip|pending."""
    sym = {"done": "&#10003;", "fail": "&#10005;", "skip": "&ndash;", "pending": "&middot;", "run": "&hellip;"}
    parts = []
    for i, (label, state, detail) in enumerate(steps):
        parts.append(f"<div class='step {state}'><div class='dot'>{sym.get(state, '&middot;')}</div>"
                     f"<div class='lbl'>{escape(label)}<span class='st'>{escape(detail)}</span></div></div>")
    st.markdown("<div class='steps'>" + "".join(parts) + "</div>", unsafe_allow_html=True)


def metric_card(name: str, before: str, after: str, before_frac: Optional[float] = None,
                after_frac: Optional[float] = None, before_label: str = "Original", after_label: str = "Restored") -> str:
    """Two-value card. *_frac (0..1) draws a progress bar only when the metric has a bounded scale."""
    def bar(f):
        return "" if f is None else f"<div class='bar'><i style='width:{max(0.0, min(1.0, f)) * 100:.0f}%'></i></div>"
    return (f"<div class='card'><div class='mname'>{escape(name)}</div><div class='mrow'>"
            f"<div><small>{escape(before_label)}</small><b>{escape(before)}</b>{bar(before_frac)}</div>"
            f"<div><small>{escape(after_label)}</small><b>{escape(after)}</b>{bar(after_frac)}</div></div></div>")


def kv(rows: list) -> str:
    return "".join(f"<div class='kv'><span>{escape(str(k))}</span><span>{v}</span></div>" for k, v in rows)


def pill(action: Optional[str]) -> str:
    a = action or "none"
    return f"<span class='pill {escape(a)}'>{escape(a)}</span>"
