"""
Router: OCR (Optical Character Recognition)
Uses OpenCV for preprocessing + Tesseract for text extraction from images/scanned PDFs
"""

from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import shutil
import os
import uuid

from services.ocr_service import OCRService
from config import settings

router = APIRouter()
ocr_service = OCRService()


@router.post("/extract")
async def extract_text_from_image(
    file: UploadFile = File(...),
    enhance: bool = True,        # Apply OpenCV preprocessing
    language: str = "eng"        # Tesseract language code
):
    """
    Extract text from image or scanned PDF.
    Pipeline:
    1. Load image with OpenCV
    2. Preprocessing: grayscale → denoise → adaptive threshold → deskew
    3. Run Tesseract OCR
    4. Return extracted text + confidence score
    """
    allowed = ["image/png", "image/jpeg", "image/jpg", "image/tiff", "application/pdf"]
    if file.content_type not in allowed:
        raise HTTPException(status_code=400, detail="Only images and PDFs supported for OCR")

    # Save temp file
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    file_id = str(uuid.uuid4())
    ext = os.path.splitext(file.filename)[-1]
    temp_path = os.path.join(settings.UPLOAD_DIR, f"ocr_{file_id}{ext}")

    with open(temp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    result = await ocr_service.extract_text(temp_path, enhance=enhance, language=language)

    # Cleanup temp file
    os.remove(temp_path)

    return JSONResponse({
        "extracted_text": result["text"],
        "confidence": result["confidence"],
        "word_count": result["word_count"],
        "preprocessing_applied": enhance,
        "language": language
    })
