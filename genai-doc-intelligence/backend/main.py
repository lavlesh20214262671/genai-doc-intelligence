"""
GenAI Document Intelligence & NLP Pipeline
FastAPI Backend - Main Application
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional, List
import uvicorn
import os

from routers import document, qa, nlp, ocr
from config import settings

app = FastAPI(
    title="GenAI Document Intelligence API",
    description="End-to-end AI pipeline for document understanding using LLMs, RAG, and NLP",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(document.router, prefix="/api/document", tags=["Document Processing"])
app.include_router(qa.router, prefix="/api/qa", tags=["Q&A / RAG"])
app.include_router(nlp.router, prefix="/api/nlp", tags=["NLP Tasks"])
app.include_router(ocr.router, prefix="/api/ocr", tags=["OCR"])


@app.get("/")
async def root():
    return {"message": "GenAI Document Intelligence API", "status": "running"}


@app.get("/health")
async def health():
    return {"status": "healthy", "version": "1.0.0"}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
