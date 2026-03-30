# MedEase — Medical Report OCR and Summarization System

A production-grade data science pipeline for automated medical report
understanding. Handles scanned images, PDFs, and typed text across
blood test, radiology, and discharge summary report types.

---

## Project Structure

```
medease/
├── configs/
│   └── config.yaml              # All hyperparameters and paths
├── data/
│   ├── raw/                     # Original downloaded datasets
│   ├── processed/               # Cleaned and tokenized data
│   └── models/                  # Saved model checkpoints
├── src/
│   ├── ocr/
│   │   ├── preprocessor.py      # Image preprocessing pipeline
│   │   └── engine.py            # Multi-engine OCR ensemble
│   ├── ner/
│   │   └── medical_ner.py       # scispaCy-based NER + rule-based
│   ├── rag/
│   │   └── retriever.py         # ChromaDB vector store + retrieval
│   ├── summarizer/
│   │   └── model.py             # BART / Flan-T5 / LED summarizer
│   └── evaluation/
│       └── metrics.py           # ROUGE, BERTScore, clinical metrics
├── streamlit_app/
│   ├── app.py                   # Main Streamlit entry point
│   ├── pages/
│   │   ├── 01_Upload_Report.py  # Report upload and OCR page
│   │   ├── 02_Train_Model.py    # Training dashboard page
│   │   └── 03_Evaluation.py     # Evaluation and metrics page
│   └── components/
│       └── ui.py                # Reusable UI components
├── scripts/
│   ├── download_datasets.py     # Download and prepare datasets
│   ├── train.py                 # Model fine-tuning script
│   └── evaluate.py              # Standalone evaluation script
├── tests/
│   ├── test_ocr.py
│   ├── test_ner.py
│   ├── test_summarizer.py
│   └── test_pipeline.py
├── requirements.txt
└── README.md
```

---

## Setup and Installation

### Step 1 — Clone and create virtual environment

```bash
git clone <your-repo-url>
cd medease
python -m venv venv
# Windows
venv\Scripts\activate
# Mac / Linux
source venv/bin/activate
```

### Step 2 — Install system dependencies

**Windows:**
Download and install Tesseract from:
https://github.com/UB-Mannheim/tesseract/wiki
Add Tesseract to PATH (usually C:\Program Files\Tesseract-OCR)

**Mac:**
```bash
brew install tesseract poppler
```

**Linux / Ubuntu:**
```bash
sudo apt-get install tesseract-ocr poppler-utils libgl1
```

### Step 3 — Install Python dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Download datasets

```bash
python scripts/download_datasets.py
```

This downloads and prepares:
- MeQSum (4,732 medical question-summary pairs)
- PubMed Summarization subset (2,000 abstracts)
- Generates 1,000 synthetic medical reports for training

### Step 5 — Train the summarization model

```bash
python scripts/train.py --config configs/config.yaml
```

Training takes approximately 30-90 minutes on a modern GPU.
On CPU it will use the base Flan-T5 model without fine-tuning.

### Step 6 — Run evaluation

```bash
python scripts/evaluate.py
```

Outputs a full evaluation report with ROUGE and BERTScore metrics.

### Step 7 — Launch the Streamlit interface

```bash
streamlit run streamlit_app/app.py
```

Open http://localhost:8501 in your browser.

---

## Minimum Requirements

- Python 3.9 or higher
- 8 GB RAM (16 GB recommended for training)
- GPU optional but speeds up training significantly
- 5 GB disk space for datasets and models

---

## Datasets Used

| Dataset | Size | Purpose |
|---|---|---|
| MeQSum | 4,732 pairs | Question summarization training and eval |
| PubMed Summarization | 2,000 docs | Biomedical text pretraining |
| Synthetic Reports | 1,000 reports | Blood test / radiology / discharge training |

---

## Models

| Task | Model | Notes |
|---|---|---|
| Summarization (short) | google/flan-t5-base | Instruction-tuned, fast |
| Summarization (long) | facebook/bart-large-cnn | Strong general summarization |
| Embeddings (RAG) | all-MiniLM-L6-v2 | 384-dim sentence embeddings |
| NER | en_core_sci_lg | scispaCy biomedical NER |
