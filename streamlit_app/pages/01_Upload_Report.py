"""
streamlit_app/pages/01_Upload_Report.py

Report upload, OCR, NER, and summarization page.
"""

import sys
import io
import time
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from streamlit_app.components.ui import (
    inject_global_css, page_header, section_label,
    one_liner_block, summary_block, render_tags, divider, log_block
)

st.set_page_config(page_title="MedEase — Upload Report", layout="wide")
inject_global_css()


# ---------------------------------------------------------------------------
# Session-level resource initialisation (cached)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_pipeline():
    from src.ocr.preprocessor import MedicalImagePreprocessor
    from src.ocr.engine import OCREngine, PDFExtractor
    from src.ner.medical_ner import MedicalNER
    from src.rag.retriever import MedicalRAGRetriever
    from src.summarizer.model import MedEaseSummarizer
    import yaml

    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    preprocessor = MedicalImagePreprocessor(
        upscale_min_width=cfg["ocr"]["upscale_min_width"],
        denoise_h=cfg["ocr"]["denoise_h"],
        clahe_clip_limit=cfg["ocr"]["clahe_clip_limit"],
    )
    ocr = OCREngine(tesseract_config=cfg["ocr"]["tesseract_config"])
    pdf_extractor = PDFExtractor(preprocessor, ocr)
    ner = MedicalNER(
        primary_model=cfg["ner"]["spacy_model"],
        fallback_model=cfg["ner"]["spacy_fallback"],
    )
    rag = MedicalRAGRetriever(
        embedding_model=cfg["rag"]["embedding_model"],
        persist_dir=cfg["rag"]["chroma_persist_dir"],
    )
    model_dir = Path(cfg["training"]["output_dir"])
    custom_model = str(model_dir) if model_dir.exists() else None
    summarizer = MedEaseSummarizer(
        custom_model_path=custom_model,
        use_rag=True,
        num_beams=cfg["summarizer"]["num_beams"],
        length_penalty=cfg["summarizer"]["length_penalty"],
    )
    return preprocessor, ocr, pdf_extractor, ner, rag, summarizer


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

page_header("Upload Report", "Analyse any medical report in seconds.")

preprocessor, ocr_engine, pdf_extractor, ner, rag, summarizer = load_pipeline()

left, right = st.columns([1, 1], gap="large")

# ------------------------------------------------------------------
# LEFT — Input
# ------------------------------------------------------------------
with left:
    section_label("Input")

    input_mode = st.selectbox(
        "Input type",
        ["Image (JPG / PNG)", "PDF", "Paste Text"],
        label_visibility="collapsed",
    )

    raw_text = ""
    ocr_log_lines = []
    uploaded_pil = None

    if input_mode == "Image (JPG / PNG)":
        uploaded_file = st.file_uploader(
            "Upload report image", type=["jpg", "jpeg", "png"],
            label_visibility="collapsed"
        )
        if uploaded_file:
            img_bytes = uploaded_file.read()
            uploaded_pil = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            st.image(uploaded_pil, caption="Uploaded image", use_container_width=True)

            show_stages = st.checkbox("Show preprocessing stages", value=False)

    elif input_mode == "PDF":
        uploaded_file = st.file_uploader(
            "Upload PDF report", type=["pdf"],
            label_visibility="collapsed"
        )

    else:
        raw_text = st.text_area(
            "Paste report text",
            height=260,
            placeholder="Paste the full text of the medical report here...",
            label_visibility="collapsed",
        )

    divider()

    section_label("Options")
    summary_tier = st.select_slider(
        "Summary detail",
        options=["One-liner only", "Structured", "Full (structured + detailed)"],
        value="Structured",
        label_visibility="collapsed",
    )
    use_rag = st.checkbox("Use RAG (clinical guidelines)", value=True)
    show_ner = st.checkbox("Show extracted entities", value=True)

    divider()
    run_btn = st.button("Analyse Report")


# ------------------------------------------------------------------
# RIGHT — Output
# ------------------------------------------------------------------
with right:
    if not run_btn:
        st.markdown("""
        <div style="height:100%;display:flex;flex-direction:column;justify-content:center;
                    align-items:center;min-height:400px;">
            <div style="font-family:'IBM Plex Mono',monospace;font-size:0.72rem;
                        color:#1e2433;letter-spacing:0.15em;text-transform:uppercase;">
                awaiting input
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.stop()

    # ------------------------------------------------------------------
    # Step 1: Extract text
    # ------------------------------------------------------------------
    section_label("Processing")
    log_placeholder = st.empty()
    logs = []

    def log(msg: str):
        logs.append(msg)
        log_placeholder.markdown(
            f'<div class="log-block">' + "\n".join(logs[-12:]) + "</div>",
            unsafe_allow_html=True
        )

    log("Starting pipeline...")

    with st.spinner(""):
        t_start = time.time()

        if input_mode == "Image (JPG / PNG)" and uploaded_pil is not None:
            log("Preprocessing image...")
            tmp_path = "/tmp/_medease_upload.png"
            uploaded_pil.save(tmp_path)

            orig, binary, pil_processed = preprocessor.preprocess(tmp_path)
            log(f"Preprocessed: {orig.shape[1]}x{orig.shape[0]}px")

            if show_stages:
                stages = preprocessor.get_pipeline_stages(tmp_path)
                stage_names = list(stages.keys())
                ncols = 4
                rows = [stage_names[i:i+ncols] for i in range(0, len(stage_names), ncols)]
                for row in rows:
                    cols = st.columns(len(row))
                    for col, name in zip(cols, row):
                        with col:
                            col.image(stages[name], caption=name, clamp=True, use_container_width=True)

            log("Running OCR ensemble...")
            ocr_result = ocr_engine.extract(tmp_path, pil_processed)
            raw_text = ocr_result["text"]
            log(f"OCR done  engine={ocr_result['engine']}  conf={ocr_result['confidence']:.1f}%  time={ocr_result['elapsed_seconds']}s")
            for eng, res in ocr_result["all_results"].items():
                log(f"  {eng:12s}  conf={res['confidence']:.1f}%  chars={len(res['text'])}")

        elif input_mode == "PDF" and "uploaded_file" in dir() and uploaded_file is not None:
            log("Extracting text from PDF...")
            tmp_pdf = "/tmp/_medease_upload.pdf"
            with open(tmp_pdf, "wb") as f:
                f.write(uploaded_file.read())
            pdf_result = pdf_extractor.extract(tmp_pdf)
            raw_text = pdf_result["text"]
            log(f"PDF done  pages={pdf_result['total_pages']}  digital={pdf_result['digital_pages']}  ocr={pdf_result['ocr_pages']}")

        elif input_mode == "Paste Text":
            if not raw_text.strip():
                st.error("Please paste some text before clicking Analyse.")
                st.stop()
            log(f"Using pasted text  chars={len(raw_text)}")

        if not raw_text or len(raw_text.strip()) < 20:
            st.error("Could not extract sufficient text. Please try a clearer image or a different input.")
            st.stop()

        # Step 2: NER
        log("Running medical NER...")
        analysis = ner.analyse(raw_text)
        log(f"NER done  scale={analysis.report_scale}  entities={analysis.text_length}chars")

        # Step 3: Summarize
        log(f"Summarizing ({analysis.report_scale} document)...")
        summarizer.use_rag = use_rag
        result = summarizer.summarize(
            raw_text,
            report_scale=analysis.report_scale,
            rag_retriever=rag if use_rag else None,
            abnormal_labs=analysis.abnormal_labs,
        )
        elapsed = round(time.time() - t_start, 1)
        log(f"Done  model={result['model_key']}  total_time={elapsed}s")

    # ------------------------------------------------------------------
    # Display results
    # ------------------------------------------------------------------
    divider()

    # Metadata row
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Report Type", result["report_type"].replace("_", " ").title())
    col_b.metric("Scale", analysis.report_scale)
    col_c.metric("Model", result["model_key"])
    col_d.metric("Time", f"{elapsed}s")

    divider()

    # One-liner
    section_label("Summary — One Line")
    one_liner_block(result["one_liner"])

    # Structured summary
    if summary_tier in ("Structured", "Full (structured + detailed)"):
        section_label("Summary — Structured")
        summary_block(result["structured"])

    # Detailed narrative
    if summary_tier == "Full (structured + detailed)":
        section_label("Summary — Detailed Clinical Narrative")
        summary_block(result["detailed"])

    # Abnormal findings
    divider()
    section_label("Abnormal Findings")
    if analysis.abnormal_labs:
        tags = [f"{name}: {lv.value} {lv.unit}" for name, lv in analysis.abnormal_labs.items()]
        render_tags(tags, style="abnormal")
    else:
        st.markdown(
            '<span class="normal-tag">No significant abnormal values detected</span>',
            unsafe_allow_html=True
        )

    # Entities
    if show_ner:
        divider()
        e = analysis.entities
        entity_map = {
            "Diseases": e.diseases,
            "Medications": e.medications,
            "Anatomy": e.anatomy,
            "Procedures": e.procedures,
        }
        for cat, items in entity_map.items():
            if items:
                section_label(cat)
                render_tags(items[:10], style="entity")

    # RAG context
    if use_rag and result.get("rag_context"):
        divider()
        section_label("RAG Context Retrieved")
        log_block(result["rag_context"][:600])

    # Raw extracted text
    with st.expander("Raw extracted text"):
        st.text(raw_text[:3000])
