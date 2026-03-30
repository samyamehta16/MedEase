"""
src/ocr/preprocessor.py

Image preprocessing pipeline for medical report images.
Handles deskewing, denoising, contrast enhancement, and binarization.
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage import filters
from loguru import logger
from pathlib import Path


class MedicalImagePreprocessor:
    """
    Multi-stage preprocessing pipeline optimised for medical document images.
    Each stage can be toggled independently via constructor flags.
    """

    def __init__(
        self,
        upscale_min_width: int = 1000,
        denoise_h: int = 10,
        clahe_clip_limit: float = 2.0,
        clahe_tile_size: int = 8,
        deskew_min_angle: float = 0.5,
        debug: bool = False,
    ):
        self.upscale_min_width = upscale_min_width
        self.denoise_h = denoise_h
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_size = clahe_tile_size
        self.deskew_min_angle = deskew_min_angle
        self.debug = debug

    # ------------------------------------------------------------------
    # Individual stages
    # ------------------------------------------------------------------

    def load(self, source) -> np.ndarray:
        """Load from file path string, Path object, or numpy array."""
        if isinstance(source, (str, Path)):
            img = cv2.imread(str(source))
            if img is None:
                raise FileNotFoundError(f"Cannot load image: {source}")
            return img
        if isinstance(source, np.ndarray):
            return source.copy()
        # PIL Image
        pil = source.convert("RGB")
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    def to_grayscale(self, img: np.ndarray) -> np.ndarray:
        if len(img.shape) == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img

    def upscale_if_small(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        if w < self.upscale_min_width:
            scale = self.upscale_min_width / w
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            if self.debug:
                logger.debug(f"Upscaled {w} -> {img.shape[1]}px")
        return img

    def deskew(self, gray: np.ndarray) -> np.ndarray:
        """Correct skew using probabilistic Hough line detection."""
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100, minLineLength=100, maxLineGap=10)
        if lines is None:
            return gray
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 != x1:
                angles.append(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if not angles:
            return gray
        median_angle = float(np.median(angles))
        if abs(median_angle) > self.deskew_min_angle:
            h, w = gray.shape
            M = cv2.getRotationMatrix2D((w / 2, h / 2), median_angle, 1)
            gray = cv2.warpAffine(
                gray, M, (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
            if self.debug:
                logger.debug(f"Deskewed by {median_angle:.2f} degrees")
        return gray

    def denoise(self, gray: np.ndarray) -> np.ndarray:
        return cv2.fastNlMeansDenoising(
            gray, h=self.denoise_h, templateWindowSize=7, searchWindowSize=21
        )

    def enhance_contrast(self, gray: np.ndarray) -> np.ndarray:
        """CLAHE local contrast enhancement."""
        clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit,
            tileGridSize=(self.clahe_tile_size, self.clahe_tile_size),
        )
        return clahe.apply(gray)

    def binarize(self, gray: np.ndarray) -> np.ndarray:
        """Adaptive Gaussian thresholding — handles uneven lighting."""
        return cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=15,
            C=8,
        )

    def morphological_cleanup(self, binary: np.ndarray) -> np.ndarray:
        """Remove small noise dots and fill tiny holes."""
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------

    def preprocess(self, source) -> tuple[np.ndarray, np.ndarray, Image.Image]:
        """
        Run the full preprocessing pipeline.

        Returns
        -------
        original_bgr : np.ndarray
        preprocessed_binary : np.ndarray
        pil_image : PIL.Image  (ready for Tesseract)
        """
        img = self.load(source)
        img = self.upscale_if_small(img)
        gray = self.to_grayscale(img)
        gray = self.deskew(gray)
        gray = self.denoise(gray)
        gray = self.enhance_contrast(gray)
        binary = self.binarize(gray)
        binary = self.morphological_cleanup(binary)
        pil_img = Image.fromarray(binary)
        return img, binary, pil_img

    def get_pipeline_stages(self, source) -> dict[str, np.ndarray]:
        """
        Return every intermediate stage as a dict.
        Used by the Streamlit debug view.
        """
        img = self.load(source)
        img = self.upscale_if_small(img)
        gray = self.to_grayscale(img)
        deskewed = self.deskew(gray.copy())
        denoised = self.denoise(deskewed)
        enhanced = self.enhance_contrast(denoised)
        binary = self.binarize(enhanced)
        final = self.morphological_cleanup(binary)

        return {
            "Original": cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
            "Grayscale": gray,
            "Deskewed": deskewed,
            "Denoised": denoised,
            "CLAHE Enhanced": enhanced,
            "Adaptive Threshold": binary,
            "Morphological Cleanup": final,
        }


def create_synthetic_report_image(text: str, output_path: str = "/tmp/test_report.png") -> str:
    """
    Render a text string as a synthetic scanned-looking report image.
    Used for unit tests and demo purposes.
    """
    lines = text.split("\n")
    line_height = 22
    img_h = max(600, len(lines) * line_height + 80)
    img_w = 950
    img = Image.new("RGB", (img_w, img_h), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "C:/Windows/Fonts/cour.ttf",
    ]
    font = None
    for fp in font_paths:
        try:
            font = ImageFont.truetype(fp, 13)
            break
        except Exception:
            pass
    if font is None:
        font = ImageFont.load_default()

    for i, line in enumerate(lines):
        draw.text((40, 40 + i * line_height), line, fill=(20, 20, 20), font=font)

    # Add subtle scan noise
    arr = np.array(img)
    noise = np.random.randint(0, 12, arr.shape, dtype=np.uint8)
    arr = np.clip(arr.astype(np.int32) - noise, 0, 255).astype(np.uint8)
    result = Image.fromarray(arr)
    result.save(output_path)
    return output_path
