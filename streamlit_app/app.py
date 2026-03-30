"""
streamlit_app/app.py

MedEase — main Streamlit entry point.
Run with: streamlit run streamlit_app/app.py
"""

import sys
from pathlib import Path
import streamlit as st

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from streamlit_app.components.ui import inject_global_css, page_header, section_label, divider

st.set_page_config(
    page_title="MedEase",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_global_css()

# Sidebar navigation
with st.sidebar:
    st.markdown("""
    <div style="font-family:'IBM Plex Mono',monospace;font-size:1.1rem;font-weight:600;
                color:#f1f5f9;margin-bottom:0.3rem;">MEDEASE</div>
    <div style="font-family:'IBM Plex Mono',monospace;font-size:0.65rem;color:#64748b;
                letter-spacing:0.1em;margin-bottom:1.5rem;">MEDICAL REPORT ANALYSIS</div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style="font-family:'IBM Plex Mono',monospace;font-size:0.7rem;color:#64748b;line-height:1.9;">
    Use the pages in the sidebar<br>
    to navigate between modules.<br><br>
    <b style="color:#94a3b8;">01</b> Upload Report<br>
    <b style="color:#94a3b8;">02</b> Train Model<br>
    <b style="color:#94a3b8;">03</b> Evaluation<br>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style="font-family:'IBM Plex Mono',monospace;font-size:0.65rem;color:#374151;">
    v1.0.0 &nbsp;|&nbsp; Flan-T5 + BART<br>
    OCR: Tesseract + EasyOCR<br>
    RAG: ChromaDB
    </div>
    """, unsafe_allow_html=True)


# Home page
page_header("Home", "Automated medical report understanding and summarization.")

col1, col2 = st.columns([3, 2])

with col1:
    st.markdown("""
    <div style="font-size:0.95rem;line-height:1.8;color:#94a3b8;max-width:560px;">
    MedEase is a production-grade data science pipeline that converts
    any medical report — scanned image, PDF, or typed text — into a
    concise, clinically grounded summary.<br><br>
    The system combines multi-engine OCR, biomedical named entity
    recognition, retrieval-augmented generation from clinical guidelines,
    and fine-tuned transformer models trained on MeQSum, PubMed, and
    synthetic medical data.
    </div>
    """, unsafe_allow_html=True)

    divider()

    section_label("Pipeline")
    st.markdown("""
    <div style="font-family:'IBM Plex Mono',monospace;font-size:0.78rem;
                color:#64748b;line-height:2.1;background:#0a0e1a;
                border:1px solid #1e2433;border-radius:4px;padding:1rem 1.2rem;">
    Report Input (Image / PDF / Text)<br>
    &nbsp;&nbsp;&nbsp;&darr;<br>
    OCR Ensemble &nbsp;<span style="color:#f59e0b;">[Tesseract + EasyOCR + PaddleOCR]</span><br>
    &nbsp;&nbsp;&nbsp;&darr;<br>
    Text Cleaning &amp; Structure Recovery<br>
    &nbsp;&nbsp;&nbsp;&darr;<br>
    Medical NER &nbsp;<span style="color:#f59e0b;">[scispaCy en_core_sci_lg]</span><br>
    &nbsp;&nbsp;&nbsp;&darr;<br>
    RAG Retrieval &nbsp;<span style="color:#f59e0b;">[ChromaDB + MiniLM]</span><br>
    &nbsp;&nbsp;&nbsp;&darr;<br>
    Adaptive Summarization &nbsp;<span style="color:#f59e0b;">[Flan-T5 / BART / LED]</span><br>
    &nbsp;&nbsp;&nbsp;&darr;<br>
    Three-tier Output: One-liner / Structured / Detailed
    </div>
    """, unsafe_allow_html=True)

with col2:
    section_label("Capabilities")

    caps = [
        ("Input Formats", "Image, PDF, Raw Text"),
        ("OCR Engines", "Tesseract, EasyOCR, PaddleOCR"),
        ("Report Types", "Blood Test, Radiology, Discharge"),
        ("Summary Tiers", "One-liner, Structured, Detailed"),
        ("NER Engine", "scispaCy biomedical"),
        ("RAG Backend", "ChromaDB vector store"),
        ("Models", "Flan-T5, BART, LED"),
        ("Evaluation", "ROUGE, BERTScore, Coverage"),
    ]

    for label, value in caps:
        st.markdown(f"""
        <div style="display:flex;justify-content:space-between;align-items:center;
                    border-bottom:1px solid #1e2433;padding:0.5rem 0;">
            <span style="font-family:'IBM Plex Mono',monospace;font-size:0.72rem;
                         color:#64748b;text-transform:uppercase;letter-spacing:0.08em;">
                {label}
            </span>
            <span style="font-family:'IBM Plex Mono',monospace;font-size:0.78rem;color:#e2e8f0;">
                {value}
            </span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    section_label("Quick Start")
    st.markdown("""
    <ol style="font-size:0.82rem;color:#94a3b8;line-height:2.1;padding-left:1.2rem;">
        <li>Run <code style="color:#f59e0b;">python scripts/download_datasets.py</code></li>
        <li>Run <code style="color:#f59e0b;">python scripts/train.py</code></li>
        <li>Navigate to <b>Upload Report</b> in the sidebar</li>
        <li>Upload a medical report and click Analyse</li>
    </ol>
    """, unsafe_allow_html=True)
