"""
tests/test_ner.py

Unit tests for the MedicalNER module.
Run with: pytest tests/test_ner.py -v
"""

import sys
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ner.medical_ner import MedicalNER, LabValue, ClinicalEntities, ClinicalAnalysis


BLOOD_TEST_TEXT = """
COMPLETE BLOOD COUNT
Patient: Arjun Sharma   Age/Sex: 45/M   Date: 01-Jan-2025

Haemoglobin       9.8    g/dL    LOW
WBC Count         13.5   x10^9/L HIGH
Platelets         420    x10^9/L Normal
Fasting Glucose   145    mg/dL   HIGH
HbA1c             7.2    %       HIGH
LDL Cholesterol   185    mg/dL   HIGH
Serum Creatinine  1.8    mg/dL   HIGH
eGFR              52     mL/min  LOW
ALT               75     U/L     HIGH
TSH               6.2    mIU/L   HIGH

Reporting Pathologist: Dr. R. Krishnaswamy
"""

RADIOLOGY_TEXT = """
RADIOLOGY REPORT
Modality: Chest X-Ray PA View

FINDINGS:
The lung fields show right lower lobe consolidation with air bronchograms.
No pleural effusion or pneumothorax identified.
Heart size is within normal limits.

IMPRESSION:
Right lower lobe pneumonia consistent with community-acquired pneumonia.
Suggest clinical correlation and appropriate antibiotic therapy.
"""

DISCHARGE_TEXT = """
DISCHARGE SUMMARY
Patient: Priya Patel   Age/Sex: 38/F
DOA: 01-Jan-2025   DOD: 07-Jan-2025

FINAL DIAGNOSIS:
Community Acquired Pneumonia (CAP), right lower lobe

TREATMENT GIVEN:
IV Ceftriaxone 2g OD x 7 days.
IV Azithromycin 500mg OD x 3 days.
Nebulisation with Salbutamol BD.

DISCHARGE MEDICATIONS:
Tab Augmentin 625mg BD x 7 days.
Tab Azithromycin 500mg OD x 2 days.
Syp Mucolite 10ml BD.

FOLLOW-UP:
Review in 2 weeks with pulmonologist.
"""

SHORT_TEXT = "Patient has mild fever."
MEDIUM_TEXT = RADIOLOGY_TEXT
LONG_TEXT = BLOOD_TEST_TEXT * 2
EXTRA_LONG_TEXT = BLOOD_TEST_TEXT * 8


@pytest.fixture(scope="module")
def ner():
    return MedicalNER()


# ---------------------------------------------------------------------------
# Instantiation
# ---------------------------------------------------------------------------

class TestMedicalNERInstantiation:

    def test_instantiates_without_error(self):
        ner = MedicalNER()
        assert ner is not None

    def test_instantiates_with_custom_models(self):
        ner = MedicalNER(primary_model="en_core_web_sm", fallback_model="en_core_web_sm")
        assert ner is not None


# ---------------------------------------------------------------------------
# Lab value extraction
# ---------------------------------------------------------------------------

class TestLabValueExtraction:

    def test_extracts_lab_values_from_blood_test(self, ner):
        lab_values = ner.extract_lab_values(BLOOD_TEST_TEXT)
        assert len(lab_values) > 0

    def test_lab_value_has_correct_fields(self, ner):
        lab_values = ner.extract_lab_values(BLOOD_TEST_TEXT)
        for name, lv in lab_values.items():
            assert isinstance(lv, LabValue)
            assert isinstance(lv.name, str)
            assert isinstance(lv.value, str)
            assert isinstance(lv.unit, str)
            assert isinstance(lv.flag, str)

    def test_extracts_numeric_values(self, ner):
        lab_values = ner.extract_lab_values(BLOOD_TEST_TEXT)
        for name, lv in lab_values.items():
            # Value should be parseable as float
            try:
                float(lv.value.replace("<", "").replace(">", "").strip())
            except ValueError:
                pytest.fail(f"Non-numeric value for {name}: '{lv.value}'")

    def test_no_lab_values_in_plain_text(self, ner):
        lab_values = ner.extract_lab_values("The patient is feeling much better today.")
        assert len(lab_values) == 0


# ---------------------------------------------------------------------------
# Entity extraction
# ---------------------------------------------------------------------------

class TestEntityExtraction:

    def test_returns_clinical_entities_object(self, ner):
        entities = ner.extract_entities(BLOOD_TEST_TEXT)
        assert isinstance(entities, ClinicalEntities)

    def test_entities_are_lists(self, ner):
        entities = ner.extract_entities(BLOOD_TEST_TEXT)
        assert isinstance(entities.diseases, list)
        assert isinstance(entities.medications, list)
        assert isinstance(entities.lab_tests, list)
        assert isinstance(entities.anatomy, list)
        assert isinstance(entities.procedures, list)
        assert isinstance(entities.abnormal_flags, list)

    def test_detects_abnormal_flags_in_blood_test(self, ner):
        entities = ner.extract_entities(BLOOD_TEST_TEXT)
        assert len(entities.abnormal_flags) > 0

    def test_extracts_medications_from_discharge(self, ner):
        entities = ner.extract_entities(DISCHARGE_TEXT)
        assert len(entities.medications) > 0

    def test_no_duplicate_entities(self, ner):
        entities = ner.extract_entities(BLOOD_TEST_TEXT * 3)
        for attr in ("diseases", "medications", "lab_tests", "anatomy"):
            items = getattr(entities, attr)
            assert len(items) == len(set(items)), f"Duplicates in {attr}"


# ---------------------------------------------------------------------------
# Report scale detection
# ---------------------------------------------------------------------------

class TestReportScaleDetection:

    def test_short_text_classified_short(self, ner):
        assert ner._determine_scale(len(SHORT_TEXT)) == "SHORT"

    def test_medium_text_classified_medium(self, ner):
        assert ner._determine_scale(600) == "MEDIUM"

    def test_long_text_classified_long(self, ner):
        assert ner._determine_scale(3000) == "LONG"

    def test_extra_long_text_classified_extra_long(self, ner):
        assert ner._determine_scale(6000) == "EXTRA_LONG"

    def test_boundary_short_medium(self, ner):
        assert ner._determine_scale(499) == "SHORT"
        assert ner._determine_scale(500) == "MEDIUM"

    def test_boundary_medium_long(self, ner):
        assert ner._determine_scale(1999) == "MEDIUM"
        assert ner._determine_scale(2000) == "LONG"


# ---------------------------------------------------------------------------
# Full analysis
# ---------------------------------------------------------------------------

class TestFullAnalysis:

    def test_returns_clinical_analysis_object(self, ner):
        result = ner.analyse(BLOOD_TEST_TEXT)
        assert isinstance(result, ClinicalAnalysis)

    def test_analysis_has_all_fields(self, ner):
        result = ner.analyse(BLOOD_TEST_TEXT)
        assert hasattr(result, "entities")
        assert hasattr(result, "lab_values")
        assert hasattr(result, "abnormal_labs")
        assert hasattr(result, "report_scale")
        assert hasattr(result, "text_length")

    def test_text_length_matches(self, ner):
        result = ner.analyse(BLOOD_TEST_TEXT)
        assert result.text_length == len(BLOOD_TEST_TEXT)

    def test_abnormal_labs_subset_of_lab_values(self, ner):
        result = ner.analyse(BLOOD_TEST_TEXT)
        for name in result.abnormal_labs:
            assert name in result.lab_values

    def test_blood_test_has_abnormal_values(self, ner):
        result = ner.analyse(BLOOD_TEST_TEXT)
        # Our sample has several HIGH/LOW values
        assert len(result.abnormal_labs) > 0

    def test_scale_set_correctly_for_long(self, ner):
        result = ner.analyse(LONG_TEXT)
        assert result.report_scale in ("MEDIUM", "LONG", "EXTRA_LONG")

    def test_empty_text_does_not_crash(self, ner):
        result = ner.analyse("")
        assert result is not None
        assert result.report_scale == "SHORT"

    def test_radiology_analysis(self, ner):
        result = ner.analyse(RADIOLOGY_TEXT)
        assert isinstance(result, ClinicalAnalysis)
        assert result.text_length == len(RADIOLOGY_TEXT)

    def test_discharge_summary_medications(self, ner):
        result = ner.analyse(DISCHARGE_TEXT)
        assert len(result.entities.medications) > 0
