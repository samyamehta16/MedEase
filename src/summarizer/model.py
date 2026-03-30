"""
src/summarizer/model.py

Adaptive summarization engine.
Selects the best transformer model based on report scale,
optionally augments input with RAG context, and generates
three output tiers: one-liner, structured, and detailed.
"""

from __future__ import annotations
import re
from pathlib import Path
from loguru import logger


# ---------------------------------------------------------------------------
# Text cleaning (inline, no circular imports)
# ---------------------------------------------------------------------------

_OCR_CORRECTIONS = [
    (r"\brn\b", "m"),
    (r"(?<=[0-9])O(?=[^a-zA-Z])", "0"),
    (r"(?<=[0-9])l(?=[^a-zA-Z])", "1"),
    (r"\bmg/d[Ll]\b", "mg/dL"),
    (r"\bg/d[Ll]\b", "g/dL"),
    (r"\bmIU/[Ll]\b", "mIU/L"),
]


def clean_text(text: str) -> str:
    for pattern, replacement in _OCR_CORRECTIONS:
        text = re.sub(pattern, replacement, text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

MODEL_REGISTRY = {
    "flan-t5-base": {
        "model_id": "google/flan-t5-base",
        "type": "seq2seq",
        "max_input": 512,
    },
    "bart-large-cnn": {
        "model_id": "facebook/bart-large-cnn",
        "type": "seq2seq",
        "max_input": 1024,
    },
    "led-base": {
        "model_id": "allenai/led-base-16384",
        "type": "led",
        "max_input": 4096,
    },
}

SCALE_PARAMS = {
    "SHORT":      {"min_len": 30,  "max_len": 100,  "model_key": "flan-t5-base"},
    "MEDIUM":     {"min_len": 60,  "max_len": 200,  "model_key": "bart-large-cnn"},
    "LONG":       {"min_len": 100, "max_len": 300,  "model_key": "bart-large-cnn"},
    "EXTRA_LONG": {"min_len": 150, "max_len": 450,  "model_key": "led-base"},
}

REPORT_PROMPTS = {
    "blood_test": (
        "Summarize this blood test report. Highlight abnormal values, "
        "their clinical significance, and recommended follow-up actions:"
    ),
    "radiology": (
        "Summarize this radiology report including key findings, "
        "clinical impression, and management recommendations:"
    ),
    "discharge": (
        "Summarize this discharge summary including final diagnosis, "
        "treatment given, condition at discharge, and follow-up instructions:"
    ),
    "general": "Provide a concise clinical summary of the following medical document:",
}


# ---------------------------------------------------------------------------
# Summarizer
# ---------------------------------------------------------------------------

class MedEaseSummarizer:
    """
    Lazy-loading summarizer.
    Models are loaded into memory only when first needed.
    """

    def __init__(
        self,
        custom_model_path: str | None = None,
        use_rag: bool = True,
        num_beams: int = 4,
        length_penalty: float = 2.0,
        no_repeat_ngram_size: int = 3,
    ):
        self.custom_model_path = custom_model_path
        self.use_rag = use_rag
        self.num_beams = num_beams
        self.length_penalty = length_penalty
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self._loaded: dict[str, tuple] = {}
        self._device = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_device(self):
        if self._device is None:
            import torch
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Using device: {self._device}")
        return self._device

    def _load_model(self, model_key: str):
        if model_key in self._loaded:
            return self._loaded[model_key]

        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, LEDForConditionalGeneration, LEDTokenizer

        # If a fine-tuned model is available, use it for the primary key
        if model_key == "flan-t5-base" and self.custom_model_path and Path(self.custom_model_path).exists():
            model_id = self.custom_model_path
            logger.info(f"Loading fine-tuned model from: {model_id}")
        else:
            model_id = MODEL_REGISTRY[model_key]["model_id"]
            logger.info(f"Loading pretrained model: {model_id}")

        device = self._get_device()
        dtype = torch.float16 if device == "cuda" else torch.float32
        cfg = MODEL_REGISTRY[model_key]

        if cfg["type"] == "led":
            tokenizer = LEDTokenizer.from_pretrained(cfg["model_id"])
            model = LEDForConditionalGeneration.from_pretrained(cfg["model_id"], torch_dtype=dtype).to(device)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_id, torch_dtype=dtype).to(device)

        model.eval()
        self._loaded[model_key] = (model, tokenizer)
        return model, tokenizer

    def _tokenize(self, text: str, tokenizer, max_length: int):
        return tokenizer(
            text,
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
        )

    def _generate(self, model, inputs, cfg, min_len: int, max_len: int):
        import torch
        device = self._get_device()
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        gen_kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            num_beams=self.num_beams,
            min_length=min_len,
            max_length=max_len,
            length_penalty=self.length_penalty,
            early_stopping=True,
            no_repeat_ngram_size=self.no_repeat_ngram_size,
        )

        if cfg["type"] == "led":
            global_attn = torch.zeros_like(input_ids)
            global_attn[:, 0] = 1
            gen_kwargs["global_attention_mask"] = global_attn

        with torch.no_grad():
            output_ids = model.generate(**gen_kwargs)

        return output_ids

    # ------------------------------------------------------------------
    # Core summarization
    # ------------------------------------------------------------------

    def _summarize_chunk(
        self,
        text: str,
        model_key: str,
        min_len: int,
        max_len: int,
        prompt: str = "",
    ) -> str:
        model, tokenizer = self._load_model(model_key)
        cfg = MODEL_REGISTRY[model_key]

        if "flan" in model_key or "t5" in model_key:
            input_text = f"{prompt}\n\n{text}" if prompt else text
        else:
            input_text = text

        max_input = cfg["max_input"] - 30
        inputs = self._tokenize(input_text, tokenizer, max_input)
        output_ids = self._generate(model, inputs, cfg, min_len, max_len)
        return tokenizer.decode(output_ids[0], skip_special_tokens=True)

    def _chunk_text(self, text: str, chunk_words: int = 700, overlap: int = 80) -> list[str]:
        words = text.split()
        chunks = []
        i = 0
        while i < len(words):
            chunk = " ".join(words[i : i + chunk_words])
            chunks.append(chunk)
            i += chunk_words - overlap
        return chunks

    def _hierarchical_summarize(
        self,
        text: str,
        model_key: str,
        min_len: int,
        max_len: int,
        prompt: str = "",
    ) -> str:
        chunks = self._chunk_text(text)
        if len(chunks) == 1:
            return self._summarize_chunk(text, model_key, min_len, max_len, prompt)

        # Summarize each chunk
        partials = [self._summarize_chunk(c, model_key, 30, 120, prompt) for c in chunks]
        merged = " ".join(partials)
        return self._summarize_chunk(
            merged, model_key, min_len, max_len,
            "Consolidate these partial summaries into a single coherent clinical summary:"
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def detect_report_type(self, text: str) -> str:
        tl = text.lower()
        if any(w in tl for w in ("haemoglobin", "hba1c", "wbc", "platelet", "complete blood")):
            return "blood_test"
        if any(w in tl for w in ("impression", "radiology", "x-ray", "mri", "ct scan", "ultrasound")):
            return "radiology"
        if any(w in tl for w in ("discharge", "admission", "ward", "doa", "dod")):
            return "discharge"
        return "general"

    def summarize(
        self,
        text: str,
        report_scale: str,
        rag_retriever=None,
        abnormal_labs: dict | None = None,
    ) -> dict:
        """
        Generate three summary tiers for a report.

        Parameters
        ----------
        text : str
        report_scale : str  (SHORT / MEDIUM / LONG / EXTRA_LONG)
        rag_retriever : MedicalRAGRetriever or None
        abnormal_labs : dict or None

        Returns
        -------
        dict with keys: one_liner, structured, detailed,
                        report_type, model_key, rag_context
        """
        text = clean_text(text)
        report_type = self.detect_report_type(text)
        params = SCALE_PARAMS.get(report_scale, SCALE_PARAMS["MEDIUM"])
        model_key = params["model_key"]
        prompt = REPORT_PROMPTS.get(report_type, REPORT_PROMPTS["general"])

        # RAG
        rag_context = ""
        if self.use_rag and rag_retriever is not None:
            rag_context = rag_retriever.retrieve_as_context(text[:500])

        rag_prefix = f"Relevant clinical guidelines:\n{rag_context}\n\n" if rag_context else ""
        augmented_text = rag_prefix + text

        # One-liner
        one_liner = self._summarize_chunk(
            text, "flan-t5-base", 15, 50,
            f"Summarize in one sentence the key finding of this {report_type.replace('_', ' ')} report:"
        )

        # Structured summary
        structured_prompt = (
            f"{prompt}\n"
            "Provide output as: [Key Findings] [Abnormal Values] [Clinical Significance] [Recommendations]"
        )
        structured = self._hierarchical_summarize(
            augmented_text, model_key, params["min_len"], params["max_len"], structured_prompt
        )

        # Detailed narrative
        detail_prompt = (
            f"Write a detailed clinical narrative for a physician reviewing this {report_type.replace('_', ' ')} "
            "report. Include interpretation, differential diagnoses, and evidence-based management."
        )
        detailed = self._hierarchical_summarize(
            augmented_text, model_key, params["max_len"], params["max_len"] + 150, detail_prompt
        )

        return {
            "one_liner": one_liner,
            "structured": structured,
            "detailed": detailed,
            "report_type": report_type,
            "model_key": model_key,
            "report_scale": report_scale,
            "rag_context": rag_context[:400] if rag_context else None,
        }
