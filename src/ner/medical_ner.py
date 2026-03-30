"""
src/ner/medical_ner.py

Medical Named Entity Recognition.
Primary: scispaCy en_core_sci_lg
Fallback: rule-based patterns for medications, lab tests, abnormal flags.
Also extracts structured lab values from tabular text.
"""

import re
from dataclasses import dataclass, field
from typing import Optional
from loguru import logger


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class LabValue:
    name: str
    value: str
    unit: str
    flag: str  # H, L, N, *


@dataclass
class ClinicalEntities:
    diseases: list[str] = field(default_factory=list)
    medications: list[str] = field(default_factory=list)
    lab_tests: list[str] = field(default_factory=list)
    anatomy: list[str] = field(default_factory=list)
    procedures: list[str] = field(default_factory=list)
    abnormal_flags: list[str] = field(default_factory=list)


@dataclass
class ClinicalAnalysis:
    entities: ClinicalEntities
    lab_values: dict[str, LabValue]
    abnormal_labs: dict[str, LabValue]
    report_scale: str  # SHORT / MEDIUM / LONG / EXTRA_LONG
    text_length: int


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class MedicalNER:
    """
    Two-layer NER:
    1. scispaCy deep learning model (preferred)
    2. Rule-based patterns as fallback / augmentation
    """

    MEDICATION_PATTERNS = [
        r"\b(?:Tab|Syp|Inj|Cap|IV|IM|SC|SR|XR)\s+([A-Z][a-z]+(?:\s+[0-9]+(?:mg|mcg|g|ml|IU)?)?)",
        r"\b([A-Z][a-z]+(?:mycin|cillin|prazole|sartan|statin|olol|pril|ine|ate|mab|nib))\b",
    ]

    ABNORMAL_PATTERN = re.compile(
        r"\b(elevated|raised|increased|high|low|decreased|reduced|abnormal|borderline)\b",
        re.IGNORECASE,
    )

    # Lab value row pattern: Name   <value>   <unit>
    LAB_VALUE_PATTERN = re.compile(
        r"([A-Za-z][A-Za-z0-9 ()\-/]+?)\s{2,}"
        r"([<>]?\s*[0-9]+\.?[0-9]*)\s*"
        r"([a-zA-Z/%\u00b2\u00b3]+(?:/[a-zA-Z]+)?)?"
        r"(?:\s+([HL*\u2191\u2193]))?"
    )

    SCALE_THRESHOLDS = {"short": 500, "medium": 2000, "long": 5000}

    def __init__(self, primary_model: str = "en_core_sci_lg", fallback_model: str = "en_core_web_sm"):
        self.nlp = None
        self._load_spacy(primary_model, fallback_model)

    def _load_spacy(self, primary: str, fallback: str):
        import spacy
        for model_name in (primary, fallback):
            try:
                self.nlp = spacy.load(model_name)
                logger.info(f"Loaded spaCy model: {model_name}")
                return
            except Exception:
                logger.warning(f"spaCy model not found: {model_name}")
        logger.warning("No spaCy model loaded — using rule-based NER only")

    # ------------------------------------------------------------------
    # Extraction methods
    # ------------------------------------------------------------------

    def extract_entities(self, text: str) -> ClinicalEntities:
        ents = ClinicalEntities()

        # scispaCy
        if self.nlp:
            doc = self.nlp(text[: 100_000])
            for ent in doc.ents:
                label = ent.label_.lower()
                if label in ("disease", "disorder", "sign_symptom", "syndrome"):
                    ents.diseases.append(ent.text)
                elif label in ("chemical", "drug", "medication"):
                    ents.medications.append(ent.text)
                elif label in ("body_part", "organ", "tissue"):
                    ents.anatomy.append(ent.text)
                elif label in ("procedure",):
                    ents.procedures.append(ent.text)
                elif re.match(r"^[A-Z]{2,8}$", ent.text):
                    ents.lab_tests.append(ent.text)

        # Rule-based medication augmentation
        for pat in self.MEDICATION_PATTERNS:
            for m in re.finditer(pat, text):
                med = m.group(1) if m.lastindex else m.group(0)
                med = med.strip()
                if med and med not in ents.medications:
                    ents.medications.append(med)

        # Abnormal flags
        for m in self.ABNORMAL_PATTERN.finditer(text):
            ents.abnormal_flags.append(m.group(0).lower())

        # Deduplicate while preserving order
        for attr in ("diseases", "medications", "lab_tests", "anatomy", "procedures", "abnormal_flags"):
            setattr(ents, attr, list(dict.fromkeys(getattr(ents, attr))))

        return ents

    def extract_lab_values(self, text: str) -> dict[str, LabValue]:
        lab_values: dict[str, LabValue] = {}
        for m in self.LAB_VALUE_PATTERN.finditer(text):
            name = m.group(1).strip()
            value = m.group(2).strip()
            unit = (m.group(3) or "").strip()
            flag = (m.group(4) or "N").strip()
            if 2 < len(name) < 50:
                lab_values[name] = LabValue(name=name, value=value, unit=unit, flag=flag)
        return lab_values

    def _determine_scale(self, length: int) -> str:
        if length < self.SCALE_THRESHOLDS["short"]:
            return "SHORT"
        if length < self.SCALE_THRESHOLDS["medium"]:
            return "MEDIUM"
        if length < self.SCALE_THRESHOLDS["long"]:
            return "LONG"
        return "EXTRA_LONG"

    def analyse(self, text: str) -> ClinicalAnalysis:
        """Full analysis: entities + lab values + scale detection."""
        entities = self.extract_entities(text)
        lab_values = self.extract_lab_values(text)
        abnormal = {
            name: lv for name, lv in lab_values.items()
            if lv.flag in ("H", "L", "*", "\u2191", "\u2193")
        }
        return ClinicalAnalysis(
            entities=entities,
            lab_values=lab_values,
            abnormal_labs=abnormal,
            report_scale=self._determine_scale(len(text)),
            text_length=len(text),
        )
