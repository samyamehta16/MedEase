"""
streamlit_app/components/ui.py

Reusable styled UI components for the MedEase Streamlit interface.
Design language: clinical-utilitarian — white, dark slate, amber accent.
Monospace typography. Dense information layout.
"""

import streamlit as st


def inject_global_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'IBM Plex Sans', sans-serif;
    }

    .stApp {
        background-color: #0f1117;
        color: #e2e8f0;
    }

    .main-header {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.05rem;
        font-weight: 500;
        color: #94a3b8;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        margin-bottom: 0.2rem;
    }

    .main-title {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 2.8rem;
        font-weight: 600;
        color: #f1f5f9;
        line-height: 1.1;
        margin-bottom: 0.5rem;
    }

    .accent-bar {
        width: 48px;
        height: 3px;
        background: #f59e0b;
        margin-bottom: 1.5rem;
    }

    .metric-card {
        background: #1e2433;
        border: 1px solid #2d3748;
        border-left: 3px solid #f59e0b;
        border-radius: 4px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
    }

    .metric-card-label {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.68rem;
        font-weight: 500;
        color: #64748b;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        margin-bottom: 0.25rem;
    }

    .metric-card-value {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 1.6rem;
        font-weight: 600;
        color: #f1f5f9;
    }

    .metric-card-sub {
        font-size: 0.75rem;
        color: #64748b;
        margin-top: 0.15rem;
    }

    .section-label {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.65rem;
        font-weight: 600;
        color: #f59e0b;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        margin-bottom: 0.6rem;
        margin-top: 1.5rem;
    }

    .summary-block {
        background: #1a2035;
        border: 1px solid #2d3748;
        border-radius: 4px;
        padding: 1.2rem 1.4rem;
        font-family: 'IBM Plex Sans', sans-serif;
        font-size: 0.92rem;
        line-height: 1.7;
        color: #cbd5e1;
        margin-bottom: 0.75rem;
    }

    .one-liner-block {
        background: #1a2035;
        border: 1px solid #f59e0b;
        border-radius: 4px;
        padding: 1rem 1.4rem;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.88rem;
        color: #fde68a;
        margin-bottom: 0.75rem;
    }

    .abnormal-tag {
        display: inline-block;
        background: #7f1d1d;
        border: 1px solid #ef4444;
        color: #fca5a5;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        padding: 0.2rem 0.6rem;
        border-radius: 3px;
        margin: 0.2rem;
    }

    .normal-tag {
        display: inline-block;
        background: #14532d;
        border: 1px solid #22c55e;
        color: #86efac;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        padding: 0.2rem 0.6rem;
        border-radius: 3px;
        margin: 0.2rem;
    }

    .entity-tag {
        display: inline-block;
        background: #1e3a5f;
        border: 1px solid #3b82f6;
        color: #93c5fd;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        padding: 0.2rem 0.6rem;
        border-radius: 3px;
        margin: 0.2rem;
    }

    .ocr-confidence {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.78rem;
        color: #94a3b8;
    }

    .status-ok {
        color: #22c55e;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.8rem;
    }

    .status-warn {
        color: #f59e0b;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.8rem;
    }

    .status-error {
        color: #ef4444;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.8rem;
    }

    .log-block {
        background: #0a0e1a;
        border: 1px solid #1e2433;
        border-radius: 4px;
        padding: 0.8rem 1rem;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        color: #64748b;
        white-space: pre-wrap;
        max-height: 220px;
        overflow-y: auto;
        margin-bottom: 0.75rem;
    }

    .divider {
        border: none;
        border-top: 1px solid #1e2433;
        margin: 1.5rem 0;
    }

    /* Streamlit widget overrides */
    .stButton > button {
        background-color: #f59e0b;
        color: #0f1117;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.82rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        border: none;
        border-radius: 3px;
        padding: 0.55rem 1.4rem;
        width: 100%;
    }
    .stButton > button:hover {
        background-color: #fbbf24;
        color: #0f1117;
    }

    .stTextArea textarea {
        background-color: #1a2035;
        color: #e2e8f0;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.82rem;
        border: 1px solid #2d3748;
        border-radius: 4px;
    }

    .stFileUploader {
        background-color: #1a2035;
        border: 1px dashed #2d3748;
        border-radius: 4px;
    }

    .stSelectbox > div > div {
        background-color: #1a2035;
        color: #e2e8f0;
        border: 1px solid #2d3748;
    }

    .stProgress > div > div {
        background-color: #f59e0b;
    }

    .stSlider .stSlider-thumb {
        background-color: #f59e0b;
    }

    .stMetric {
        background: #1e2433;
        border: 1px solid #2d3748;
        border-radius: 4px;
        padding: 0.6rem;
    }

    div[data-testid="metric-container"] {
        background: #1e2433;
        border: 1px solid #2d3748;
        border-left: 3px solid #f59e0b;
        border-radius: 4px;
        padding: 0.8rem 1rem;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #0a0e1a;
        border-right: 1px solid #1e2433;
    }

    section[data-testid="stSidebar"] .stMarkdown {
        color: #94a3b8;
    }
    </style>
    """, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = ""):
    st.markdown(f'<div class="main-header">MedEase / {title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="main-title">{title}</div>', unsafe_allow_html=True)
    st.markdown('<div class="accent-bar"></div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<p style="color:#64748b;font-size:0.9rem;margin-bottom:1.5rem;">{subtitle}</p>', unsafe_allow_html=True)


def section_label(text: str):
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)


def one_liner_block(text: str):
    st.markdown(f'<div class="one-liner-block">{text}</div>', unsafe_allow_html=True)


def summary_block(text: str):
    st.markdown(f'<div class="summary-block">{text}</div>', unsafe_allow_html=True)


def render_tags(items: list[str], style: str = "entity"):
    css_class = f"{style}-tag"
    html = "".join(f'<span class="{css_class}">{item}</span>' for item in items)
    st.markdown(html, unsafe_allow_html=True)


def metric_card(label: str, value: str, sub: str = ""):
    sub_html = f'<div class="metric-card-sub">{sub}</div>' if sub else ""
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-card-label">{label}</div>
        <div class="metric-card-value">{value}</div>
        {sub_html}
    </div>
    """, unsafe_allow_html=True)


def log_block(text: str):
    st.markdown(f'<div class="log-block">{text}</div>', unsafe_allow_html=True)


def divider():
    st.markdown('<hr class="divider">', unsafe_allow_html=True)


def status(text: str, level: str = "ok"):
    css = f"status-{level}"
    prefix = {"ok": "[OK]", "warn": "[WARN]", "error": "[ERROR]"}.get(level, "")
    st.markdown(f'<span class="{css}">{prefix} {text}</span>', unsafe_allow_html=True)
