"""
tests/test_ocr.py

Unit tests for the OCR preprocessing and engine modules.
Run with: pytest tests/test_ocr.py -v
"""

import sys
import numpy as np
import pytest
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.ocr.preprocessor import MedicalImagePreprocessor, create_synthetic_report_image


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def preprocessor():
    return MedicalImagePreprocessor(debug=False)


@pytest.fixture(scope="module")
def sample_image_path(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("images")
    path = str(tmp / "sample_report.png")
    text = (
        "COMPLETE BLOOD COUNT\n"
        "Haemoglobin    13.5    g/dL    Normal\n"
        "WBC Count      6.2     x10^9/L Normal\n"
        "Platelets      280     x10^9/L Normal\n"
        "Fasting Glucose 105    mg/dL   Normal\n"
        "HbA1c          5.9     %       Normal\n"
        "Reporting Pathologist: Dr. R. Krishnaswamy\n"
    )
    create_synthetic_report_image(text, output_path=path)
    return path


@pytest.fixture(scope="module")
def sample_pil_image(sample_image_path):
    return Image.open(sample_image_path).convert("RGB")


# ---------------------------------------------------------------------------
# Preprocessor tests
# ---------------------------------------------------------------------------

class TestMedicalImagePreprocessor:

    def test_load_from_path(self, preprocessor, sample_image_path):
        img = preprocessor.load(sample_image_path)
        assert img is not None
        assert len(img.shape) == 3
        assert img.shape[2] == 3

    def test_load_from_pil(self, preprocessor, sample_pil_image):
        img = preprocessor.load(sample_pil_image)
        assert img is not None
        assert len(img.shape) == 3

    def test_load_from_array(self, preprocessor):
        arr = np.zeros((100, 200, 3), dtype=np.uint8)
        img = preprocessor.load(arr)
        assert img.shape == (100, 200, 3)

    def test_load_missing_file_raises(self, preprocessor):
        with pytest.raises(FileNotFoundError):
            preprocessor.load("/nonexistent/path/image.png")

    def test_to_grayscale_rgb(self, preprocessor, sample_image_path):
        img = preprocessor.load(sample_image_path)
        gray = preprocessor.to_grayscale(img)
        assert len(gray.shape) == 2

    def test_to_grayscale_already_gray(self, preprocessor):
        gray_in = np.zeros((100, 200), dtype=np.uint8)
        gray_out = preprocessor.to_grayscale(gray_in)
        assert gray_out.shape == (100, 200)

    def test_upscale_small_image(self, preprocessor):
        small = np.zeros((200, 400, 3), dtype=np.uint8)
        scaled = preprocessor.upscale_if_small(small, min_width=1000)
        assert scaled.shape[1] >= 1000

    def test_upscale_large_image_unchanged(self, preprocessor):
        large = np.zeros((400, 1200, 3), dtype=np.uint8)
        result = preprocessor.upscale_if_small(large, min_width=1000)
        assert result.shape[1] == 1200

    def test_deskew_returns_same_shape(self, preprocessor, sample_image_path):
        img = preprocessor.load(sample_image_path)
        gray = preprocessor.to_grayscale(img)
        deskewed = preprocessor.deskew(gray)
        assert deskewed.shape == gray.shape

    def test_denoise_output_shape(self, preprocessor, sample_image_path):
        img = preprocessor.load(sample_image_path)
        gray = preprocessor.to_grayscale(img)
        denoised = preprocessor.denoise(gray)
        assert denoised.shape == gray.shape

    def test_enhance_contrast_output_range(self, preprocessor, sample_image_path):
        img = preprocessor.load(sample_image_path)
        gray = preprocessor.to_grayscale(img)
        enhanced = preprocessor.enhance_contrast(gray)
        assert enhanced.min() >= 0
        assert enhanced.max() <= 255

    def test_binarize_output_binary(self, preprocessor, sample_image_path):
        img = preprocessor.load(sample_image_path)
        gray = preprocessor.to_grayscale(img)
        binary = preprocessor.binarize(gray)
        unique_vals = set(np.unique(binary).tolist())
        assert unique_vals.issubset({0, 255})

    def test_full_preprocess_returns_three_outputs(self, preprocessor, sample_image_path):
        orig, binary, pil_img = preprocessor.preprocess(sample_image_path)
        assert orig is not None
        assert binary is not None
        assert pil_img is not None
        assert len(orig.shape) == 3
        assert len(binary.shape) == 2

    def test_pipeline_stages_returns_all_stages(self, preprocessor, sample_image_path):
        stages = preprocessor.get_pipeline_stages(sample_image_path)
        expected_keys = {
            "Original", "Grayscale", "Deskewed",
            "Denoised", "CLAHE Enhanced",
            "Adaptive Threshold", "Morphological Cleanup"
        }
        assert set(stages.keys()) == expected_keys

    def test_pipeline_stages_correct_types(self, preprocessor, sample_image_path):
        stages = preprocessor.get_pipeline_stages(sample_image_path)
        for name, arr in stages.items():
            assert isinstance(arr, np.ndarray), f"{name} is not ndarray"


# ---------------------------------------------------------------------------
# Synthetic image creation
# ---------------------------------------------------------------------------

class TestSyntheticImageCreation:

    def test_creates_file(self, tmp_path):
        out = str(tmp_path / "test.png")
        result = create_synthetic_report_image("Hello World\nLine 2", output_path=out)
        assert result == out
        assert Path(out).exists()

    def test_output_is_valid_image(self, tmp_path):
        out = str(tmp_path / "test.png")
        create_synthetic_report_image("Test report content\nLine 2\nLine 3", output_path=out)
        img = Image.open(out)
        assert img.width > 0
        assert img.height > 0

    def test_long_text_creates_tall_image(self, tmp_path):
        long_text = "\n".join([f"Line {i}: Some medical data here" for i in range(50)])
        out = str(tmp_path / "long.png")
        create_synthetic_report_image(long_text, output_path=out)
        img = Image.open(out)
        assert img.height > 400


# ---------------------------------------------------------------------------
# OCR Engine tests (without real model calls)
# ---------------------------------------------------------------------------

class TestOCREngineSetup:

    def test_ocr_engine_instantiation(self):
        from src.ocr.engine import OCREngine
        engine = OCREngine()
        assert engine is not None
        assert engine.tesseract_config == "--oem 3 --psm 6"

    def test_ocr_engine_custom_config(self):
        from src.ocr.engine import OCREngine
        engine = OCREngine(tesseract_config="--oem 1 --psm 3")
        assert engine.tesseract_config == "--oem 1 --psm 3"

    def test_tesseract_returns_string(self, sample_image_path):
        from src.ocr.engine import OCREngine
        engine = OCREngine()
        pil_img = Image.open(sample_image_path).convert("L")
        text, conf = engine._run_tesseract(pil_img)
        assert isinstance(text, str)
        assert isinstance(conf, float)
        assert 0.0 <= conf <= 100.0

    def test_tesseract_extracts_some_text(self, sample_image_path):
        from src.ocr.engine import OCREngine
        _, _, pil_processed = MedicalImagePreprocessor().preprocess(sample_image_path)
        engine = OCREngine()
        text, conf = engine._run_tesseract(pil_processed)
        # Should extract at least some characters from the synthetic report
        assert len(text) > 10

    def test_extract_returns_required_keys(self, sample_image_path):
        from src.ocr.engine import OCREngine
        engine = OCREngine()
        result = engine.extract(sample_image_path)
        required_keys = {"text", "confidence", "engine", "all_results", "elapsed_seconds"}
        assert required_keys.issubset(set(result.keys()))

    def test_extract_best_engine_in_all_results(self, sample_image_path):
        from src.ocr.engine import OCREngine
        engine = OCREngine()
        result = engine.extract(sample_image_path)
        assert result["engine"] in result["all_results"]

    def test_elapsed_seconds_positive(self, sample_image_path):
        from src.ocr.engine import OCREngine
        engine = OCREngine()
        result = engine.extract(sample_image_path)
        assert result["elapsed_seconds"] > 0
