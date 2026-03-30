"""
streamlit_app/pages/02_Train_Model.py

Training dashboard — monitor dataset stats, trigger fine-tuning,
and track progress from the Streamlit UI.
"""

import sys
import json
import subprocess
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from streamlit_app.components.ui import (
    inject_global_css, page_header, section_label, divider,
    metric_card, log_block, status
)

st.set_page_config(page_title="MedEase — Train Model", layout="wide")
inject_global_css()

page_header("Train Model", "Fine-tune the summarization model on medical report datasets.")

# ---------------------------------------------------------------------------
# Dataset status check
# ---------------------------------------------------------------------------

processed_dir = Path("data/processed")
model_dir = Path("data/models/flan-t5-medease")

section_label("Dataset Status")

splits = {}
for split in ("train", "val", "test"):
    path = processed_dir / f"{split}.json"
    if path.exists():
        with open(path) as f:
            data = json.load(f)
        splits[split] = data
    else:
        splits[split] = None

col1, col2, col3, col4 = st.columns(4)

with col1:
    val = len(splits["train"]) if splits["train"] else 0
    col1.metric("Train samples", f"{val:,}" if val else "Not found")

with col2:
    val = len(splits["val"]) if splits["val"] else 0
    col2.metric("Val samples", f"{val:,}" if val else "Not found")

with col3:
    val = len(splits["test"]) if splits["test"] else 0
    col3.metric("Test samples", f"{val:,}" if val else "Not found")

with col4:
    model_exists = model_dir.exists() and any(model_dir.iterdir()) if model_dir.exists() else False
    col4.metric("Trained model", "Ready" if model_exists else "Not trained")

if not splits["train"]:
    st.warning("Dataset not found. Run `python scripts/download_datasets.py` first.")

divider()

# ---------------------------------------------------------------------------
# Dataset visualisation
# ---------------------------------------------------------------------------

if splits["train"]:
    section_label("Dataset Overview")

    all_data = (splits["train"] or []) + (splits["val"] or []) + (splits["test"] or [])

    left_col, right_col = st.columns(2)

    with left_col:
        type_counts = pd.Series([d.get("type", "unknown") for d in all_data]).value_counts()
        fig = go.Figure(go.Bar(
            x=type_counts.index.tolist(),
            y=type_counts.values.tolist(),
            marker_color=["#f59e0b", "#3b82f6", "#22c55e", "#a855f7"],
            marker_line_width=0,
        ))
        fig.update_layout(
            title="Report Type Distribution",
            paper_bgcolor="#0f1117",
            plot_bgcolor="#0f1117",
            font={"color": "#94a3b8", "family": "IBM Plex Mono", "size": 11},
            title_font={"color": "#e2e8f0", "size": 13},
            xaxis={"gridcolor": "#1e2433"},
            yaxis={"gridcolor": "#1e2433"},
            margin={"l": 20, "r": 20, "t": 40, "b": 20},
        )
        st.plotly_chart(fig, use_container_width=True)

    with right_col:
        text_lengths = [len(d.get("text", "")) for d in all_data if d.get("text")]
        fig2 = go.Figure(go.Histogram(
            x=text_lengths, nbinsx=40,
            marker_color="#f59e0b", marker_line_width=0, opacity=0.85
        ))
        fig2.update_layout(
            title="Report Text Length Distribution",
            paper_bgcolor="#0f1117",
            plot_bgcolor="#0f1117",
            font={"color": "#94a3b8", "family": "IBM Plex Mono", "size": 11},
            title_font={"color": "#e2e8f0", "size": 13},
            xaxis={"gridcolor": "#1e2433", "title": "Characters"},
            yaxis={"gridcolor": "#1e2433", "title": "Count"},
            margin={"l": 20, "r": 20, "t": 40, "b": 20},
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Sample preview
    section_label("Sample Records")
    sample_df = pd.DataFrame(all_data[:8])[["id", "type", "text", "summary"]]
    sample_df["text"] = sample_df["text"].str[:120] + "..."
    sample_df["summary"] = sample_df["summary"].str[:80] + "..."
    st.dataframe(
        sample_df,
        use_container_width=True,
        height=260,
    )

divider()

# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------

section_label("Training Configuration")

cfg_col1, cfg_col2, cfg_col3 = st.columns(3)

with cfg_col1:
    epochs = st.slider("Epochs", 1, 10, 3)
    batch_size = st.selectbox("Batch size (per device)", [2, 4, 8], index=1)

with cfg_col2:
    lr = st.select_slider(
        "Learning rate",
        options=[1e-5, 2e-5, 3e-5, 5e-5],
        value=3e-5,
        format_func=lambda x: f"{x:.0e}",
    )
    max_src = st.slider("Max source length (tokens)", 128, 512, 512, step=64)

with cfg_col3:
    max_tgt = st.slider("Max target length (tokens)", 64, 256, 150, step=16)
    model_choice = st.selectbox(
        "Base model",
        ["google/flan-t5-base", "google/flan-t5-small", "facebook/bart-base"],
    )

divider()

# ---------------------------------------------------------------------------
# Launch training
# ---------------------------------------------------------------------------

section_label("Launch Training")

st.markdown("""
<p style="font-size:0.82rem;color:#64748b;margin-bottom:0.8rem;">
Training runs as a subprocess. This page shows live stdout.
For long runs, use the terminal command below instead.
</p>
""", unsafe_allow_html=True)

cmd_display = (
    f"python scripts/train.py "
    f"--epochs {epochs} "
    f"--model_id {model_choice} "
    f"--max_source_length {max_src} "
    f"--max_target_length {max_tgt}"
)
st.code(cmd_display, language="bash")

if not splits["train"]:
    st.button("Start Training", disabled=True)
    st.caption("Download datasets first before training.")
else:
    if st.button("Start Training"):
        if "training_running" not in st.session_state:
            st.session_state.training_running = False

        if st.session_state.training_running:
            st.warning("Training is already running.")
        else:
            st.session_state.training_running = True
            output_area = st.empty()
            output_lines = []

            cmd = [
                sys.executable, "scripts/train.py",
                "--epochs", str(epochs),
                "--model_id", model_choice,
                "--max_source_length", str(max_src),
                "--max_target_length", str(max_tgt),
            ]

            with st.spinner("Training in progress — this may take 30-90 minutes..."):
                try:
                    proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                    )
                    for line in proc.stdout:
                        line = line.rstrip()
                        output_lines.append(line)
                        output_area.markdown(
                            '<div class="log-block">' + "\n".join(output_lines[-30:]) + "</div>",
                            unsafe_allow_html=True
                        )
                    proc.wait()
                    if proc.returncode == 0:
                        st.success("Training complete. Model saved to data/models/flan-t5-medease")
                    else:
                        st.error(f"Training exited with code {proc.returncode}")
                except Exception as exc:
                    st.error(f"Failed to start training: {exc}")
                finally:
                    st.session_state.training_running = False

divider()

# ---------------------------------------------------------------------------
# Training history (if metrics file exists)
# ---------------------------------------------------------------------------

metrics_path = model_dir / "train_metrics.json"
if metrics_path.exists():
    section_label("Last Training Run")
    with open(metrics_path) as f:
        train_metrics = json.load(f)

    metric_cols = st.columns(len(train_metrics))
    for col, (k, v) in zip(metric_cols, train_metrics.items()):
        col.metric(k.replace("_", " ").title(), f"{v:.4f}" if isinstance(v, float) else str(v))
