"""
streamlit_app/pages/03_Evaluation.py

Evaluation dashboard — run ROUGE/BERTScore evaluation on the test set,
compare model outputs, and explore per-sample predictions.
"""

import sys
import json
import random
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from streamlit_app.components.ui import (
    inject_global_css, page_header, section_label, divider,
    one_liner_block, summary_block, log_block
)

st.set_page_config(page_title="MedEase — Evaluation", layout="wide")
inject_global_css()

page_header("Evaluation", "Benchmark the summarizer on the held-out test set.")


@st.cache_resource(show_spinner=False)
def load_pipeline_for_eval():
    from src.ner.medical_ner import MedicalNER
    from src.rag.retriever import MedicalRAGRetriever
    from src.summarizer.model import MedEaseSummarizer
    from src.evaluation.metrics import MedEaseEvaluator
    import yaml

    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)

    ner = MedicalNER(cfg["ner"]["spacy_model"], cfg["ner"]["spacy_fallback"])
    rag = MedicalRAGRetriever(cfg["rag"]["embedding_model"], cfg["rag"]["chroma_persist_dir"])
    model_dir = Path(cfg["training"]["output_dir"])
    custom_model = str(model_dir) if model_dir.exists() else None
    summarizer = MedEaseSummarizer(custom_model_path=custom_model, use_rag=True)
    evaluator = MedEaseEvaluator(cfg["evaluation"]["bertscore_model"], cfg["evaluation"]["bertscore_lang"])
    return ner, rag, summarizer, evaluator, cfg


ner, rag, summarizer, evaluator, cfg = load_pipeline_for_eval()

# ---------------------------------------------------------------------------
# Load test data
# ---------------------------------------------------------------------------

test_path = Path("data/processed/test.json")
eval_csv_path = Path("data/evaluation_report.csv")

if not test_path.exists():
    st.warning("Test data not found. Run `python scripts/download_datasets.py` first.")
    st.stop()

with open(test_path) as f:
    test_data = json.load(f)

# ---------------------------------------------------------------------------
# Evaluation controls
# ---------------------------------------------------------------------------

section_label("Evaluation Settings")

ctrl_col1, ctrl_col2, ctrl_col3 = st.columns(3)
with ctrl_col1:
    n_eval = st.slider("Samples to evaluate", min_value=5, max_value=min(100, len(test_data)), value=20)
with ctrl_col2:
    filter_type = st.multiselect(
        "Report types to include",
        options=list(set(d.get("type", "unknown") for d in test_data)),
        default=list(set(d.get("type", "unknown") for d in test_data)),
    )
with ctrl_col3:
    use_rag_eval = st.checkbox("Use RAG during evaluation", value=True)
    use_bertscore = st.checkbox("Compute BERTScore (slow)", value=False)

filtered_data = [d for d in test_data if d.get("type", "unknown") in filter_type]

st.markdown(
    f'<p style="font-size:0.78rem;color:#64748b;">'
    f'Filtered: {len(filtered_data)} samples | Evaluating: {n_eval}</p>',
    unsafe_allow_html=True
)

divider()

run_eval = st.button("Run Evaluation")

# ---------------------------------------------------------------------------
# Show previous results if they exist
# ---------------------------------------------------------------------------

if eval_csv_path.exists() and not run_eval:
    section_label("Previous Evaluation Results")
    prev_df = pd.read_csv(eval_csv_path)
    st.info(f"Showing cached results from last run ({len(prev_df)} samples). Click Run Evaluation to refresh.")

    _display_df = prev_df
else:
    _display_df = None

# ---------------------------------------------------------------------------
# Run evaluation
# ---------------------------------------------------------------------------

if run_eval:
    if len(filtered_data) == 0:
        st.error("No samples match the selected filters.")
        st.stop()

    sample = random.sample(filtered_data, min(n_eval, len(filtered_data)))
    texts = [d["text"] for d in sample]
    references = [d["summary"] for d in sample]

    def summarize_fn(text: str) -> str:
        analysis = ner.analyse(text)
        result = summarizer.summarize(
            text,
            report_scale=analysis.report_scale,
            rag_retriever=rag if use_rag_eval else None,
            abnormal_labs=analysis.abnormal_labs,
        )
        return result["structured"]

    progress = st.progress(0, text="Evaluating...")
    results_placeholder = st.empty()
    rows = []
    hyps, refs = [], []

    for i, (text, ref) in enumerate(zip(texts, references)):
        try:
            summary = summarize_fn(text)
            hyps.append(summary)
            refs.append(ref)
            rouge_s = evaluator.rouge(summary, ref)
            analysis = ner.analyse(text)
            ents = {
                "diseases": analysis.entities.diseases,
                "medications": analysis.entities.medications,
                "anatomy": analysis.entities.anatomy,
            }
            cov = evaluator.clinical_coverage(summary, ents)
            rows.append({
                "sample_id": sample[i].get("id", f"s{i}"),
                "report_type": sample[i].get("type", "unknown"),
                "summary_length": len(summary.split()),
                "input_length": len(text.split()),
                "generated_summary": summary,
                "reference": ref,
                **rouge_s,
                **cov,
            })
        except Exception as exc:
            st.warning(f"Sample {i} error: {exc}")

        progress.progress((i + 1) / len(texts), text=f"Evaluating sample {i+1}/{len(texts)}")

    eval_df = pd.DataFrame(rows)

    if use_bertscore and hyps:
        with st.spinner("Computing BERTScore..."):
            bs = evaluator.bertscore_batch(hyps, refs)
            for k, v in bs.items():
                eval_df[k] = v

    evaluator.save_report(eval_df, str(eval_csv_path))
    progress.empty()
    _display_df = eval_df
    st.success(f"Evaluation complete. {len(eval_df)} samples evaluated.")

# ---------------------------------------------------------------------------
# Display results
# ---------------------------------------------------------------------------

if _display_df is not None and len(_display_df) > 0:
    df = _display_df
    divider()

    # Metric summary cards
    section_label("Aggregate Metrics")
    metric_cols = st.columns(6)
    metric_map = [
        ("ROUGE-1 F1", "rouge1_f"),
        ("ROUGE-2 F1", "rouge2_f"),
        ("ROUGE-L F1", "rougeL_f"),
        ("Clin. Coverage", "coverage"),
        ("Avg Summary Len", "summary_length"),
        ("BERTScore F1", "bertscore_F"),
    ]
    for col, (label, key) in zip(metric_cols, metric_map):
        if key in df.columns:
            val = df[key].mean()
            col.metric(label, f"{val:.3f}" if val < 10 else f"{val:.0f}")

    divider()

    # Charts
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        rouge_data = {
            "ROUGE-1": df["rouge1_f"].mean() if "rouge1_f" in df.columns else 0,
            "ROUGE-2": df["rouge2_f"].mean() if "rouge2_f" in df.columns else 0,
            "ROUGE-L": df["rougeL_f"].mean() if "rougeL_f" in df.columns else 0,
        }
        fig = go.Figure(go.Bar(
            x=list(rouge_data.keys()),
            y=list(rouge_data.values()),
            marker_color=["#f59e0b", "#3b82f6", "#22c55e"],
            marker_line_width=0,
            text=[f"{v:.3f}" for v in rouge_data.values()],
            textposition="outside",
        ))
        fig.update_layout(
            title="ROUGE Scores (mean)",
            paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
            font={"color": "#94a3b8", "family": "IBM Plex Mono", "size": 11},
            title_font={"color": "#e2e8f0", "size": 13},
            yaxis={"gridcolor": "#1e2433", "range": [0, 1]},
            xaxis={"gridcolor": "#1e2433"},
            margin={"l": 20, "r": 20, "t": 40, "b": 20},
        )
        st.plotly_chart(fig, use_container_width=True)

    with chart_col2:
        if "rouge1_f" in df.columns:
            fig2 = go.Figure()
            for col, color in [("rouge1_f", "#f59e0b"), ("rougeL_f", "#22c55e")]:
                if col in df.columns:
                    fig2.add_trace(go.Histogram(
                        x=df[col], name=col.upper(),
                        marker_color=color, opacity=0.7, nbinsx=15
                    ))
            fig2.update_layout(
                title="ROUGE Score Distribution",
                barmode="overlay",
                paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                font={"color": "#94a3b8", "family": "IBM Plex Mono", "size": 11},
                title_font={"color": "#e2e8f0", "size": 13},
                xaxis={"gridcolor": "#1e2433"},
                yaxis={"gridcolor": "#1e2433"},
                margin={"l": 20, "r": 20, "t": 40, "b": 20},
            )
            st.plotly_chart(fig2, use_container_width=True)

    divider()

    # Per-sample explorer
    section_label("Per-Sample Explorer")
    display_cols = ["sample_id", "report_type", "rouge1_f", "rougeL_f", "summary_length"]
    display_cols = [c for c in display_cols if c in df.columns]
    selected_idx = st.dataframe(
        df[display_cols].reset_index(drop=True),
        use_container_width=True,
        height=220,
        on_select="rerun",
        selection_mode="single-row",
    )

    sel = selected_idx.selection.get("rows", []) if hasattr(selected_idx, "selection") else []
    if sel:
        idx = sel[0]
        row = df.iloc[idx]
        divider()

        ex_col1, ex_col2 = st.columns(2)
        with ex_col1:
            section_label("Generated Summary")
            summary_block(str(row.get("generated_summary", "")))
        with ex_col2:
            section_label("Reference Summary")
            summary_block(str(row.get("reference", "")))

        r1 = row.get("rouge1_f", 0)
        r2 = row.get("rouge2_f", 0)
        rL = row.get("rougeL_f", 0)
        st.markdown(
            f'<div class="log-block">ROUGE-1: {r1:.4f}   ROUGE-2: {r2:.4f}   ROUGE-L: {rL:.4f}</div>',
            unsafe_allow_html=True
        )
