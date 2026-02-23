"""
Service: OCR Pipeline
OpenCV preprocessing → Tesseract text extraction
Handles: images, scanned PDFs
"""

import asyncio
import time
from typing import Dict

import cv2
import numpy as np
import pytesseract
import fitz    # PyMuPDF for scanned PDF → image conversion


class OCRService:
    async def extract_text(self, file_path: str, enhance: bool = True, language: str = "eng") -> Dict:
        """
        Full OCR pipeline:
        1. Load image (or convert PDF page to image)
        2. OpenCV preprocessing for noise reduction and binarization
        3. Tesseract OCR with confidence scoring
        """
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, lambda: self._run_ocr(file_path, enhance, language))
        return result

    def _run_ocr(self, file_path: str, enhance: bool, language: str) -> Dict:
        start = time.time()

        # Handle PDF → images
        if file_path.lower().endswith(".pdf"):
            images = self._pdf_to_images(file_path)
        else:
            img = cv2.imread(file_path)
            if img is None:
                return {"text": "", "confidence": 0.0, "word_count": 0}
            images = [img]

        all_text = []
        all_confidences = []

        for img in images:
            if enhance:
                img = self._preprocess(img)

            # Tesseract with detailed output for confidence
            data = pytesseract.image_to_data(img, lang=language, output_type=pytesseract.Output.DICT)
            text = pytesseract.image_to_string(img, lang=language)
            all_text.append(text)

            # Average word confidence (filter out -1 values)
            confs = [c for c in data["conf"] if c != -1]
            if confs:
                all_confidences.append(sum(confs) / len(confs))

        full_text = "\n\n".join(all_text).strip()
        avg_confidence = sum(all_confidences) / len(all_confidences) if all_confidences else 0.0

        return {
            "text": full_text,
            "confidence": round(avg_confidence / 100, 4),   # Normalize 0-100 → 0-1
            "word_count": len(full_text.split()),
            "processing_time_ms": round((time.time() - start) * 1000, 2)
        }

    def _preprocess(self, img: np.ndarray) -> np.ndarray:
        """
        OpenCV preprocessing pipeline:
        1. Convert to grayscale
        2. Gaussian blur to reduce noise
        3. Adaptive thresholding (handles uneven lighting)
        4. Deskew (correct rotation)
        """
        # Grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Denoise
        denoised = cv2.GaussianBlur(gray, (3, 3), 0)

        # Adaptive threshold (better than global for scanned docs)
        binary = cv2.adaptiveThreshold(
            denoised, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11,
            C=2
        )

        # Deskew
        binary = self._deskew(binary)

        return binary

    def _deskew(self, image: np.ndarray) -> np.ndarray:
        """Correct image skew using Hough line detection"""
        coords = np.column_stack(np.where(image > 0))
        if len(coords) == 0:
            return image

        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle

        if abs(angle) < 0.5:   # Skip if nearly straight
            return image

        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return rotated

    def _pdf_to_images(self, pdf_path: str):
        """Convert each PDF page to an OpenCV image"""
        images = []
        with fitz.open(pdf_path) as doc:
            for page in doc:
                pix = page.get_pixmap(dpi=300)
                img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
                if pix.n == 4:   # RGBA → BGR
                    img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2BGR)
                images.append(img_array)
        return images
