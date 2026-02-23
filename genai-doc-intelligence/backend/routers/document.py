"""
Router: Document Upload & Processing
Handles PDF ingestion, text extraction, chunking, and embedding into FAISS
"""

from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from typing import List
import os
import shutil
import uuid

from services.document_service import DocumentService
from config import settings

router = APIRouter()
doc_service = DocumentService()


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF or text document.
    - Extracts text (with OCR fallback for scanned PDFs)
    - Splits into chunks
    - Embeds and stores in FAISS vector store
    """
    allowed_types = ["application/pdf", "text/plain", "image/png", "image/jpeg"]
    if file.content_type not in allowed_types:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {file.content_type}")

    # Save uploaded file
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    file_id = str(uuid.uuid4())
    ext = os.path.splitext(file.filename)[-1]
    save_path = os.path.join(settings.UPLOAD_DIR, f"{file_id}{ext}")

    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Process document
    result = await doc_service.process_document(save_path, file.content_type, file_id)

    return JSONResponse({
        "file_id": file_id,
        "filename": file.filename,
        "chunks_created": result["chunks"],
        "characters": result["total_chars"],
        "message": "Document processed and indexed successfully"
    })


@router.get("/list")
async def list_documents():
    """List all indexed documents"""
    docs = doc_service.list_documents()
    return {"documents": docs, "count": len(docs)}


@router.delete("/{file_id}")
async def delete_document(file_id: str):
    """Remove a document from the vector store"""
    success = doc_service.delete_document(file_id)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"message": f"Document {file_id} deleted successfully"}
