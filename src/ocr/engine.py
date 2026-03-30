"""
src/ocr/engine.py

Multi-engine OCR ensemble: Tesseract + EasyOCR + PaddleOCR.
Selects the best result by confidence score.
"""

import time
import numpy as np
from PIL import Image
from pathlib import Path
from loguru import logger

import pytesseract


class OCREngine:
    """
    Wraps three OCR engines and returns the highest-confidence result.
    Engines degrade gracefully — if PaddleOCR is unavailable, only
    Tesseract and EasyOCR are used.
    """

    def __init__(self, tesseract_config: str = "--oem 3 --psm 6", use_gpu: bool = False):
        self.tesseract_config = tesseract_config
        self.use_gpu = use_gpu
        self._easyocr_reader = None
        self._paddle_ocr = None
        self._paddle_available = False
        self._easy_available = False

    # ------------------------------------------------------------------
    # Lazy initialisation (avoids loading all models at import time)
    # ------------------------------------------------------------------

    def _init_easyocr(self):
        if self._easyocr_reader is not None:
            return
        try:
            import easyocr
            self._easyocr_reader = easyocr.Reader(["en"], gpu=self.use_gpu, verbose=False)
            self._easy_available = True
            logger.info("EasyOCR initialised")
        except Exception as exc:
            logger.warning(f"EasyOCR unavailable: {exc}")

    def _init_paddle(self):
        if self._paddle_ocr is not None or self._paddle_available:
            return
        try:
            from paddleocr import PaddleOCR
            self._paddle_ocr = PaddleOCR(
                use_angle_cls=True, lang="en",
                use_gpu=self.use_gpu, show_log=False
            )
            self._paddle_available = True
            logger.info("PaddleOCR initialised")
        except Exception as exc:
            logger.warning(f"PaddleOCR unavailable: {exc}")

    # ------------------------------------------------------------------
    # Individual engines
    # ------------------------------------------------------------------

    def _run_tesseract(self, pil_img: Image.Image) -> tuple[str, float]:
        try:
            text = pytesseract.image_to_string(pil_img, config=self.tesseract_config)
            data = pytesseract.image_to_data(
                pil_img, config=self.tesseract_config,
                output_type=pytesseract.Output.DICT
            )
            confs = [c for c in data["conf"] if c != -1]
            avg_conf = float(np.mean(confs)) if confs else 0.0
            return text.strip(), avg_conf
        except Exception as exc:
            logger.warning(f"Tesseract error: {exc}")
            return "", 0.0

    def _run_easyocr(self, img_path: str) -> tuple[str, float]:
        self._init_easyocr()
        if not self._easy_available:
            return "", 0.0
        try:
            results = self._easyocr_reader.readtext(img_path, detail=1)
            texts = [r[1] for r in results]
            confs = [r[2] for r in results]
            avg_conf = float(np.mean(confs)) * 100 if confs else 0.0
            return " ".join(texts), avg_conf
        except Exception as exc:
            logger.warning(f"EasyOCR error: {exc}")
            return "", 0.0

    def _run_paddle(self, img_path: str) -> tuple[str, float]:
        self._init_paddle()
        if not self._paddle_available:
            return "", 0.0
        try:
            result = self._paddle_ocr.ocr(img_path, cls=True)
            texts, scores = [], []
            if result and result[0]:
                for line in result[0]:
                    texts.append(line[1][0])
                    scores.append(line[1][1])
            avg_conf = float(np.mean(scores)) * 100 if scores else 0.0
            return " ".join(texts), avg_conf
        except Exception as exc:
            logger.warning(f"PaddleOCR error: {exc}")
            return "", 0.0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def extract(
        self,
        img_path: str,
        preprocessed_pil: Image.Image | None = None,
    ) -> dict:
        """
        Run all available engines on the image and return the best result.

        Parameters
        ----------
        img_path : str
            Path to the (possibly preprocessed) image on disk.
        preprocessed_pil : PIL.Image or None
            Pre-binarised image to pass to Tesseract (better accuracy).

        Returns
        -------
        dict with keys:
            text, confidence, engine, all_results, elapsed_seconds
        """
        t0 = time.time()
        results = {}

        # Tesseract
        pil_input = preprocessed_pil if preprocessed_pil is not None else Image.open(img_path).convert("L")
        tess_text, tess_conf = self._run_tesseract(pil_input)
        results["tesseract"] = {"text": tess_text, "confidence": tess_conf}

        # EasyOCR
        easy_text, easy_conf = self._run_easyocr(img_path)
        results["easyocr"] = {"text": easy_text, "confidence": easy_conf}

        # PaddleOCR
        paddle_text, paddle_conf = self._run_paddle(img_path)
        results["paddleocr"] = {"text": paddle_text, "confidence": paddle_conf}

        elapsed = round(time.time() - t0, 2)

        # Pick winner
        best_engine = max(results, key=lambda k: results[k]["confidence"])
        best = results[best_engine]

        return {
            "text": best["text"],
            "confidence": best["confidence"],
            "engine": best_engine,
            "all_results": results,
            "elapsed_seconds": elapsed,
        }

    def extract_from_pil(self, pil_img: Image.Image) -> dict:
        """Convenience method when you already have a PIL image in memory."""
        tmp_path = "/tmp/_medease_ocr_tmp.png"
        pil_img.save(tmp_path)
        return self.extract(tmp_path, preprocessed_pil=pil_img)


class PDFExtractor:
    """
    Extract text from PDF files.
    Digital PDFs: direct fitz text extraction (no OCR).
    Scanned PDFs: page-level OCR via OCREngine.
    """

    def __init__(self, preprocessor, ocr_engine: OCREngine):
        self.preprocessor = preprocessor
        self.ocr = ocr_engine

    def extract(self, pdf_path: str) -> dict:
        import fitz
        import cv2

        doc = fitz.open(pdf_path)
        pages_text = []
        ocr_count = 0

        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            page_text = page.get_text().strip()

            if len(page_text) > 50:
                pages_text.append(f"[Page {page_num + 1}]\n{page_text}")
            else:
                # Scanned — render at 300 DPI and OCR
                pix = page.get_pixmap(dpi=300)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
                if pix.n == 4:
                    arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
                tmp = f"/tmp/_medease_page_{page_num}.png"
                cv2.imwrite(tmp, arr)
                _, _, pil_img = self.preprocessor.preprocess(tmp)
                ocr_result = self.ocr.extract(tmp, pil_img)
                pages_text.append(f"[Page {page_num + 1} — OCR]\n{ocr_result['text']}")
                ocr_count += 1

        doc.close()
        return {
            "text": "\n\n".join(pages_text),
            "total_pages": len(pages_text),
            "ocr_pages": ocr_count,
            "digital_pages": len(pages_text) - ocr_count,
        }
