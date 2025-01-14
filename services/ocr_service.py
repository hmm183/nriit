"""Cross-platform OCR extraction for images and PDFs using Tesseract and PyMuPDF."""

from __future__ import annotations

import io
import os
import re
from pathlib import Path

import cv2
import fitz  # PyMuPDF
import numpy as np
import pytesseract
from PIL import Image


def clean_ocr_text(text: str) -> str:
    """Normalize whitespace while preserving printable punctuation."""
    normalized = re.sub(r"[ \t]+", " ", text)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


class OCRService:
    """Extracts readable text from images and multi-page PDF documents."""

    def __init__(self, tesseract_cmd: str | None = None) -> None:
        self.tesseract_cmd = tesseract_cmd
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

    @property
    def tesseract_available(self) -> bool:
        """Check whether the configured Tesseract binary exists or resolves."""
        cmd = pytesseract.pytesseract.tesseract_cmd
        if self.tesseract_cmd and Path(self.tesseract_cmd).is_file():
            return True
        if cmd and Path(cmd).is_file():
            return True
        try:
            pytesseract.get_tesseract_version()
            return True
        except Exception:
            return False

    def extract_from_pil(self, pil_image: Image.Image) -> str:
        """Preprocess an in-memory PIL image and run Tesseract OCR."""
        rgb = pil_image.convert("RGB")
        arr = np.array(rgb)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        # Mild denoising + contrast boost improves scanned receipts and reports.
        denoised = cv2.bilateralFilter(gray, 5, 40, 40)
        raw = pytesseract.image_to_string(denoised, lang="eng")
        return clean_ocr_text(raw)

    def extract_from_image(self, image_path: str | Path) -> str:
        """Load an image safely (supporting Unicode paths) and run OCR."""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as img:
            return self.extract_from_pil(img)

    def extract_from_pdf(self, pdf_path: str | Path) -> str:
        """Extract text from PDF via PyMuPDF, falling back to OCR on scanned pages."""
        path = Path(pdf_path)
        if not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {path}")

        chunks: list[str] = []
        with fitz.open(path) as doc:
            for page in doc:
                text = (page.get_text("text") or "").strip()
                if len(text) >= 20:
                    chunks.append(text)
                    continue
                if self.tesseract_available:
                    pix = page.get_pixmap(dpi=200)
                    with Image.open(io.BytesIO(pix.tobytes("png"))) as img:
                        ocr_page_text = self.extract_from_pil(img)
                        if ocr_page_text:
                            chunks.append(ocr_page_text)
        return clean_ocr_text("\n\n".join(chunks))

    def extract_from_document(self, file_path: str | Path) -> str:
        """Dispatch image or PDF extraction based on file extension."""
        ext = os.path.splitext(str(file_path))[1].lower().lstrip(".")
        if ext == "pdf":
            return self.extract_from_pdf(file_path)
        return self.extract_from_image(file_path)
