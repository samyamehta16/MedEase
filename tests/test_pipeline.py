"""
tests/test_pipeline.py

Integration tests for the full MedEase pipeline.
These tests exercise all modules together end-to-end.
Run with: pytest tests/test_pipeline.py -v
Slow tests (model loading): pytest tests/test_pipeline.py -v -m "not slow"
"""

import sys
import json
import pytest
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ocr.preprocessor import MedicalImagePreprocessor, create_synthetic_report_image
from src.ocr.engine import OCREngine
from src.ner.medical_ner import MedicalNER
from src.rag.retriever import MedicalRAGRetriever, MEDICAL_KNOWLEDGE_BASE
from src.evaluation.metrics import MedEaseEvaluator


SAMPLE_REPORT = """
COMPLETE BLOOD COUNT AND METABOLIC PANEL
Patient: Ananya Bose    Age/Sex: 52/F    Date: 15-Mar-2025

Haemoglobin       10.2   g/dL    LOW
WBC Count         12.8   x10^9/L HIGH
Platelets         320    x10^9/L Normal
Fasting Glucose   162    mg/dL   HIGH
HbA1c             7.8    %       HIGH
LDL Cholesterol   170    mg/dL   HIGH
Serum Creatinine  1.5    mg/dL   HIGH
eGFR              55     mL/min  LOW
TSH               7.1    mIU/L   HIGH
ALT               88     U/L     HIGH

Reporting Pathologist: Dr. S. Bhattacharya
"""


# ---------------------------------------------------------------------------
# Image-to-text pipeline
# ---------------------------------------------------------------------------

class TestImageToTextPipeline:

    @pytest.fixture(scope="class")
    def image_path(self, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("imgs")
        path = str(tmp / "report.png")
        create_synthetic_report_image(SAMPLE_REPORT, output_path=path)
        return path

    def test_synthetic_image_created(self, image_path):
        assert Path(image_path).exists()

    def test_preprocess_then_ocr(self, image_path):
        preprocessor = MedicalImagePreprocessor()
        ocr_engine = OCREngine()
        orig, binary, pil_img = preprocessor.preprocess(image_path)
        result = ocr_engine.extract(image_path, pil_img)
        assert isinstance(result["text"], str)
        assert result["confidence"] >= 0
        assert result["engine"] in ("tesseract", "easyocr", "paddleocr")

    def test_ocr_extracts_some_text_from_report_image(self, image_path):
        preprocessor = MedicalImagePreprocessor()
        ocr_engine = OCREngine()
        _, _, pil_img = preprocessor.preprocess(image_path)
        result = ocr_engine.extract(image_path, pil_img)
        # Should extract at least 50 characters from a multi-line report
        assert len(result["text"]) > 50

    def test_full_ocr_result_structure(self, image_path):
        preprocessor = MedicalImagePreprocessor()
        ocr_engine = OCREngine()
        _, _, pil_img = preprocessor.preprocess(image_path)
        result = ocr_engine.extract(image_path, pil_img)
        assert "all_results" in result
        assert "tesseract" in result["all_results"]
        for eng, res in result["all_results"].items():
            assert "text" in res
            assert "confidence" in res


# ---------------------------------------------------------------------------
# OCR-to-NER pipeline
# ---------------------------------------------------------------------------

class TestOCRToNERPipeline:

    @pytest.fixture(scope="class")
    def extracted_text(self, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("imgs2")
        path = str(tmp / "report2.png")
        create_synthetic_report_image(SAMPLE_REPORT, output_path=path)
        preprocessor = MedicalImagePreprocessor()
        ocr_engine = OCREngine()
        _, _, pil_img = preprocessor.preprocess(path)
        result = ocr_engine.extract(path, pil_img)
        # Fall back to the template text if OCR extracts too little
        if len(result["text"]) < 50:
            return SAMPLE_REPORT
        return result["text"]

    def test_ner_runs_on_ocr_output(self, extracted_text):
        ner = MedicalNER()
        analysis = ner.analyse(extracted_text)
        assert analysis is not None

    def test_scale_detected_from_ocr_output(self, extracted_text):
        ner = MedicalNER()
        analysis = ner.analyse(extracted_text)
        assert analysis.report_scale in ("SHORT", "MEDIUM", "LONG", "EXTRA_LONG")

    def test_lab_values_extracted_from_template(self):
        ner = MedicalNER()
        analysis = ner.analyse(SAMPLE_REPORT)
        assert len(analysis.lab_values) > 0

    def test_abnormal_labs_detected_from_template(self):
        ner = MedicalNER()
        analysis = ner.analyse(SAMPLE_REPORT)
        assert len(analysis.abnormal_labs) > 0


# ---------------------------------------------------------------------------
# RAG retriever
# ---------------------------------------------------------------------------

class TestRAGRetriever:

    @pytest.fixture(scope="class")
    def retriever(self, tmp_path_factory):
        persist_dir = str(tmp_path_factory.mktemp("chroma"))
        return MedicalRAGRetriever(
            embedding_model="all-MiniLM-L6-v2",
            persist_dir=persist_dir,
        )

    def test_retrieve_returns_list(self, retriever):
        results = retriever.retrieve("anaemia haemoglobin low", n_results=3)
        assert isinstance(results, list)

    def test_retrieve_correct_count(self, retriever):
        results = retriever.retrieve("blood test abnormal", n_results=3)
        assert len(results) == 3

    def test_retrieve_result_structure(self, retriever):
        results = retriever.retrieve("diabetes glucose HbA1c", n_results=2)
        for r in results:
            assert "text" in r
            assert "source" in r
            assert "distance" in r

    def test_retrieve_as_context_returns_string(self, retriever):
        context = retriever.retrieve_as_context("liver function tests elevated", n_results=2)
        assert isinstance(context, str)
        assert len(context) > 0

    def test_retrieve_diabetes_query_returns_relevant(self, retriever):
        results = retriever.retrieve("diabetes HbA1c fasting glucose", n_results=3)
        texts = " ".join(r["text"] for r in results).lower()
        assert "diabetes" in texts or "glucose" in texts or "hba1c" in texts

    def test_retriever_distances_non_negative(self, retriever):
        results = retriever.retrieve("kidney disease eGFR creatinine", n_results=3)
        for r in results:
            assert r["distance"] >= 0

    def test_add_custom_document(self, retriever):
        retriever.add_document(
            doc_id="custom_001",
            text="Custom guideline: Always recheck abnormal results before acting.",
            source="Custom Guidelines",
        )
        results = retriever.retrieve("abnormal recheck results", n_results=5)
        sources = [r["source"] for r in results]
        assert "Custom Guidelines" in sources

    def test_knowledge_base_fully_indexed(self, retriever):
        collection = retriever._get_collection()
        count = collection.count()
        # Should have at least the default KB size
        assert count >= len(MEDICAL_KNOWLEDGE_BASE)


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------

class TestEvaluationMetrics:

    @pytest.fixture(scope="class")
    def evaluator(self):
        return MedEaseEvaluator()

    def test_rouge_returns_dict(self, evaluator):
        result = evaluator.rouge("The patient has anaemia.", "The patient shows signs of anaemia.")
        assert isinstance(result, dict)

    def test_rouge_required_keys(self, evaluator):
        result = evaluator.rouge("summary text", "reference text")
        for key in ("rouge1_f", "rouge2_f", "rougeL_f", "rouge1_p", "rouge1_r"):
            assert key in result

    def test_rouge_identical_texts_score_one(self, evaluator):
        text = "The patient has elevated WBC and anaemia."
        result = evaluator.rouge(text, text)
        assert result["rouge1_f"] == pytest.approx(1.0, abs=0.01)

    def test_rouge_empty_hypothesis(self, evaluator):
        result = evaluator.rouge("", "some reference text")
        assert result["rouge1_f"] == pytest.approx(0.0, abs=0.01)

    def test_rouge_empty_reference(self, evaluator):
        result = evaluator.rouge("some hypothesis text", "")
        assert result["rouge1_f"] == pytest.approx(0.0, abs=0.01)

    def test_rouge_scores_between_zero_and_one(self, evaluator):
        result = evaluator.rouge("partial overlap here", "partial content different")
        for key in ("rouge1_f", "rouge2_f", "rougeL_f"):
            assert 0.0 <= result[key] <= 1.0

    def test_clinical_coverage_all_covered(self, evaluator):
        entities = {"diseases": ["anaemia", "diabetes"], "medications": ["metformin"]}
        hypothesis = "Patient has anaemia and diabetes. Prescribed metformin."
        result = evaluator.clinical_coverage(hypothesis, entities)
        assert result["coverage"] == pytest.approx(1.0, abs=0.01)

    def test_clinical_coverage_none_covered(self, evaluator):
        entities = {"diseases": ["pneumonia", "hypertension"]}
        hypothesis = "The ECG was normal today."
        result = evaluator.clinical_coverage(hypothesis, entities)
        assert result["coverage"] == pytest.approx(0.0, abs=0.01)

    def test_clinical_coverage_empty_entities(self, evaluator):
        result = evaluator.clinical_coverage("some text", {"diseases": [], "medications": []})
        assert result["coverage"] == 0.0
        assert result["n_entities"] == 0

    def test_evaluate_batch_returns_dataframe(self, evaluator):
        import pandas as pd
        texts = [SAMPLE_REPORT, "Patient has fever and cough for 3 days."]
        refs = ["Blood test shows anaemia and diabetes.", "Fever and cough."]
        df = evaluator.evaluate_batch(
            summarize_fn=lambda t: t[:100],
            texts=texts,
            references=refs,
            n=2,
        )
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2

    def test_evaluate_batch_has_rouge_columns(self, evaluator):
        texts = ["Sample text " * 20]
        df = evaluator.evaluate_batch(
            summarize_fn=lambda t: t[:80],
            texts=texts,
            references=["Reference text."],
            n=1,
        )
        assert "rouge1_f" in df.columns
        assert "rougeL_f" in df.columns

    def test_save_report_creates_files(self, evaluator, tmp_path):
        import pandas as pd
        df = pd.DataFrame([{"rouge1_f": 0.4, "rougeL_f": 0.35, "summary_length_words": 50}])
        csv_path = str(tmp_path / "eval.csv")
        csv_out, json_out = evaluator.save_report(df, output_path=csv_path)
        assert Path(csv_out).exists()
        assert Path(json_out).exists()

    def test_save_report_json_valid(self, evaluator, tmp_path):
        import pandas as pd
        df = pd.DataFrame([{"rouge1_f": 0.5, "rouge2_f": 0.3}])
        csv_path = str(tmp_path / "eval2.csv")
        _, json_out = evaluator.save_report(df, output_path=csv_path)
        with open(json_out) as f:
            data = json.load(f)
        assert "rouge1_f" in data


# ---------------------------------------------------------------------------
# Dataset preparation (smoke test)
# ---------------------------------------------------------------------------

class TestDatasetScript:

    def test_synthetic_generation_produces_records(self):
        sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
        from download_datasets import generate_synthetic_dataset
        records = generate_synthetic_dataset(n=20)
        assert len(records) == 20

    def test_synthetic_records_have_required_fields(self):
        from scripts.download_datasets import generate_synthetic_dataset
        records = generate_synthetic_dataset(n=10)
        for rec in records:
            assert "id" in rec
            assert "type" in rec
            assert "text" in rec
            assert "summary" in rec
            assert len(rec["text"]) > 50
            assert len(rec["summary"]) > 10

    def test_synthetic_covers_all_types(self):
        from scripts.download_datasets import generate_synthetic_dataset
        records = generate_synthetic_dataset(n=60)
        types = {r["type"] for r in records}
        assert "blood_test" in types
        assert "radiology" in types
        assert "discharge" in types
