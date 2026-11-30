"""Streamlit entry point for the research prototype.

Run locally with:
    streamlit run app.py

Running `python app.py` directly only prints how to start the app.
"""
from __future__ import annotations

import logging
import sys

import config


def _running_in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
    except ImportError:
        return False
    return get_script_run_ctx() is not None


def main() -> None:
    import streamlit as st

    from ui import theme, views

    st.set_page_config(page_title="Uncertainty-gated face recognition (research prototype)", page_icon="\U0001F9E0",
                       layout="wide", initial_sidebar_state="expanded")
    logging.basicConfig(level=config.LOGGING["level"])

    theme.inject_css()
    with st.sidebar:
        theme.sidebar_brand()
        page = st.radio("Go to", views.PAGES, key="nav", label_visibility="collapsed", format_func=theme.nav_label)
        st.divider()
        if st.button("Clear uploaded images from memory", key="sidebar_clear"):
            views.clear_memory()
            st.success("Cleared.")
        st.caption("Research prototype. Runs locally; nothing is uploaded.")

    try:
        views.RENDERERS[page]()
    except Exception as exc:  # last-resort guard so one page error never exposes a raw traceback with data
        logging.getLogger("app").exception("Page failed")
        st.error(f"This page hit an unexpected error ({type(exc).__name__}). Details are in the terminal log.")


if _running_in_streamlit():
    main()
elif __name__ == "__main__":
    print("This is a Streamlit app. Start it with:\n    streamlit run app.py")
    sys.exit(0)
