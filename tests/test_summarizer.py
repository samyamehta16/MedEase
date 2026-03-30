"""
tests/test_summarizer.py

Unit tests for the MedEaseSummarizer module.
Run with: pytest tests/test_summarizer.py -v

Note: Tests that load actual transformer models are marked slow.
Run fast tests only with: pytest tests/test_summarizer.py -v -m "not slow"
"""

import sys
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.summarizer.model import (
    MedEaseSummarizer,
    clean_text,
    MODEL_REGISTRY,
    SCALE_PARAMS,
    REPORT_PROMPTS,
)


BLOOD_TEST_SAMPLE = """
COMPLETE BLOOD COUNT
Patient: Arjun Sharma   Age/Sex: 45/M   Date: 01-Jan-2025
Haemoglobin       9.8    g/dL    LOW
WBC Count         13.5   x10^9/L HIGH
Fasting Glucose   145    mg/dL   HIGH
HbA1c             7.2    %       HIGH
Reporting Pathologist: Dr. R. Krishnaswamy
"""

RADIOLOGY_SAMPLE = """
RADIOLOGY REPORT
Modality: Chest X-Ray PA View
FINDINGS:
Right lower lobe consolidation with air bronchograms noted.
No pleural effusion or pneumothorax.
IMPRESSION:
Community-acquired pneumonia, right lower lobe.
"""

DISCHARGE_SAMPLE = """
DISCHARGE SUMMARY
Final Diagnosis: Community Acquired Pneumonia
Treatment: IV Ceftriaxone 2g OD, IV Azithromycin 500mg OD
Discharge Medications: Tab Augmentin 625mg BD x 7 days
Follow-up: Review in 2 weeks with pulmonologist
"""


# ---------------------------------------------------------------------------
# Text cleaning tests
# ---------------------------------------------------------------------------

class TestCleanText:

    def test_removes_extra_spaces(self):
        result = clean_text("hello   world   test")
        assert "   " not in result

    def test_removes_extra_newlines(self):
        result = clean_text("line1\n\n\n\n\nline2")
        assert "\n\n\n" not in result

    def test_fixes_unit_ocr_error(self):
        result = clean_text("value 5.2 mg/dl result")
        assert "mg/dL" in result

    def test_strips_whitespace(self):
        result = clean_text("   text   ")
        assert result == result.strip()

    def test_empty_string(self):
        result = clean_text("")
        assert result == ""

    def test_preserves_meaningful_content(self):
        text = "Haemoglobin 12.5 g/dL Normal"
        result = clean_text(text)
        assert "Haemoglobin" in result
        assert "12.5" in result


# ---------------------------------------------------------------------------
# Configuration tests
# ---------------------------------------------------------------------------

class TestModelRegistry:

    def test_all_required_keys_present(self):
        for model_key, cfg in MODEL_REGISTRY.items():
            assert "model_id" in cfg, f"Missing model_id in {model_key}"
            assert "type" in cfg, f"Missing type in {model_key}"
            assert "max_input" in cfg, f"Missing max_input in {model_key}"

    def test_max_input_positive(self):
        for model_key, cfg in MODEL_REGISTRY.items():
            assert cfg["max_input"] > 0

    def test_type_valid(self):
        valid_types = {"seq2seq", "led"}
        for model_key, cfg in MODEL_REGISTRY.items():
            assert cfg["type"] in valid_types


class TestScaleParams:

    def test_all_scales_present(self):
        required = {"SHORT", "MEDIUM", "LONG", "EXTRA_LONG"}
        assert required.issubset(set(SCALE_PARAMS.keys()))

    def test_min_less_than_max(self):
        for scale, params in SCALE_PARAMS.items():
            assert params["min_len"] < params["max_len"], f"Scale {scale}: min >= max"

    def test_model_key_exists_in_registry(self):
        for scale, params in SCALE_PARAMS.items():
            assert params["model_key"] in MODEL_REGISTRY


class TestReportPrompts:

    def test_all_report_types_have_prompts(self):
        for rtype in ("blood_test", "radiology", "discharge", "general"):
            assert rtype in REPORT_PROMPTS

    def test_prompts_are_non_empty_strings(self):
        for rtype, prompt in REPORT_PROMPTS.items():
            assert isinstance(prompt, str)
            assert len(prompt) > 10


# ---------------------------------------------------------------------------
# Report type detection
# ---------------------------------------------------------------------------

class TestReportTypeDetection:

    @pytest.fixture(scope="class")
    def summarizer(self):
        return MedEaseSummarizer()

    def test_detects_blood_test(self, summarizer):
        assert summarizer.detect_report_type(BLOOD_TEST_SAMPLE) == "blood_test"

    def test_detects_radiology(self, summarizer):
        assert summarizer.detect_report_type(RADIOLOGY_SAMPLE) == "radiology"

    def test_detects_discharge(self, summarizer):
        assert summarizer.detect_report_type(DISCHARGE_SAMPLE) == "discharge"

    def test_unknown_returns_general(self, summarizer):
        assert summarizer.detect_report_type("The weather is nice today.") == "general"

    def test_case_insensitive_detection(self, summarizer):
        assert summarizer.detect_report_type("haemoglobin levels are normal") == "blood_test"


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

class TestChunking:

    @pytest.fixture(scope="class")
    def summarizer(self):
        return MedEaseSummarizer()

    def test_short_text_single_chunk(self, summarizer):
        text = "Short text " * 10
        chunks = summarizer._chunk_text(text, chunk_words=100)
        assert len(chunks) == 1

    def test_long_text_multiple_chunks(self, summarizer):
        text = "Word " * 2000
        chunks = summarizer._chunk_text(text, chunk_words=100, overlap=10)
        assert len(chunks) > 1

    def test_chunks_cover_all_words(self, summarizer):
        text = " ".join([f"word{i}" for i in range(500)])
        chunks = summarizer._chunk_text(text, chunk_words=100, overlap=20)
        # First word should be in first chunk
        assert "word0" in chunks[0]
        # Last word should be in last chunk
        assert "word499" in chunks[-1]

    def test_overlap_creates_continuity(self, summarizer):
        words = [f"word{i}" for i in range(200)]
        text = " ".join(words)
        chunks = summarizer._chunk_text(text, chunk_words=100, overlap=20)
        # Some words should appear in consecutive chunks
        if len(chunks) >= 2:
            set1 = set(chunks[0].split())
            set2 = set(chunks[1].split())
            assert len(set1 & set2) > 0


# ---------------------------------------------------------------------------
# Summarization — slow tests (load real models)
# ---------------------------------------------------------------------------

@pytest.mark.slow
class TestSummarizationWithModel:

    @pytest.fixture(scope="class")
    def summarizer(self):
        return MedEaseSummarizer(use_rag=False)

    def test_summarize_returns_dict(self, summarizer):
        result = summarizer.summarize(BLOOD_TEST_SAMPLE, report_scale="SHORT")
        assert isinstance(result, dict)

    def test_summarize_required_keys(self, summarizer):
        result = summarizer.summarize(BLOOD_TEST_SAMPLE, report_scale="MEDIUM")
        required = {"one_liner", "structured", "detailed", "report_type", "model_key", "report_scale"}
        assert required.issubset(set(result.keys()))

    def test_one_liner_is_short(self, summarizer):
        result = summarizer.summarize(BLOOD_TEST_SAMPLE, report_scale="MEDIUM")
        words = len(result["one_liner"].split())
        assert words <= 60, f"One-liner too long: {words} words"

    def test_one_liner_not_empty(self, summarizer):
        result = summarizer.summarize(BLOOD_TEST_SAMPLE, report_scale="MEDIUM")
        assert len(result["one_liner"].strip()) > 0

    def test_structured_summary_not_empty(self, summarizer):
        result = summarizer.summarize(BLOOD_TEST_SAMPLE, report_scale="MEDIUM")
        assert len(result["structured"].strip()) > 0

    def test_detailed_summary_not_empty(self, summarizer):
        result = summarizer.summarize(BLOOD_TEST_SAMPLE, report_scale="MEDIUM")
        assert len(result["detailed"].strip()) > 0

    def test_detailed_longer_than_structured(self, summarizer):
        result = summarizer.summarize(BLOOD_TEST_SAMPLE, report_scale="MEDIUM")
        assert len(result["detailed"]) >= len(result["structured"])

    def test_report_type_detected_correctly(self, summarizer):
        result = summarizer.summarize(BLOOD_TEST_SAMPLE, report_scale="MEDIUM")
        assert result["report_type"] == "blood_test"

    def test_model_key_valid(self, summarizer):
        result = summarizer.summarize(BLOOD_TEST_SAMPLE, report_scale="MEDIUM")
        assert result["model_key"] in MODEL_REGISTRY

    def test_summarize_radiology(self, summarizer):
        result = summarizer.summarize(RADIOLOGY_SAMPLE, report_scale="SHORT")
        assert result["report_type"] == "radiology"
        assert len(result["one_liner"]) > 0

    def test_summarize_discharge(self, summarizer):
        result = summarizer.summarize(DISCHARGE_SAMPLE, report_scale="MEDIUM")
        assert result["report_type"] == "discharge"

    def test_no_rag_context_when_disabled(self, summarizer):
        result = summarizer.summarize(BLOOD_TEST_SAMPLE, report_scale="SHORT", rag_retriever=None)
        assert result["rag_context"] is None

    def test_extra_long_scale_uses_led(self, summarizer):
        # LED is configured for EXTRA_LONG — confirm model_key mapping
        result = summarizer.summarize(BLOOD_TEST_SAMPLE * 10, report_scale="EXTRA_LONG")
        assert result["model_key"] == "led-base"
