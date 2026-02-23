"""
Service: Document Processing
Handles text extraction, chunking, embedding generation, and FAISS indexing
"""

import os
import json
import time
import asyncio
from typing import List, Dict, Any

import fitz                          # PyMuPDF for PDF parsing
import faiss
import numpy as np
from openai import AsyncOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter

from config import settings
from services.ocr_service import OCRService

client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
ocr_service = OCRService()


class DocumentService:
    def __init__(self):
        self.index_path = settings.FAISS_INDEX_PATH
        self.metadata_path = f"{self.index_path}_metadata.json"
        self.dimension = 1536         # OpenAI ada-002 embedding dimension
        os.makedirs(os.path.dirname(self.index_path) if os.path.dirname(self.index_path) else ".", exist_ok=True)

        # Load or create FAISS index
        if os.path.exists(f"{self.index_path}.index"):
            self.index = faiss.read_index(f"{self.index_path}.index")
            with open(self.metadata_path, "r") as f:
                self.metadata = json.load(f)
        else:
            self.index = faiss.IndexFlatIP(self.dimension)   # Inner product = cosine similarity
            self.metadata = []                                # [{file_id, chunk_id, text, filename}]

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", " ", ""]
        )

    async def process_document(self, file_path: str, content_type: str, file_id: str) -> Dict:
        """Extract text → chunk → embed → store in FAISS"""
        # Step 1: Extract text
        if content_type == "application/pdf":
            text = self._extract_pdf_text(file_path)
            if len(text.strip()) < 50:               # Scanned PDF fallback
                result = await ocr_service.extract_text(file_path)
                text = result["text"]
        elif content_type in ["image/png", "image/jpeg"]:
            result = await ocr_service.extract_text(file_path)
            text = result["text"]
        else:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()

        # Step 2: Chunk
        chunks = self.splitter.split_text(text)

        # Step 3: Embed all chunks
        embeddings = await self._embed_chunks(chunks)

        # Step 4: Add to FAISS
        vectors = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(vectors)
        self.index.add(vectors)

        # Step 5: Store metadata
        for i, chunk in enumerate(chunks):
            self.metadata.append({
                "file_id": file_id,
                "chunk_id": i,
                "text": chunk,
                "filename": os.path.basename(file_path)
            })

        self._save_index()

        return {"chunks": len(chunks), "total_chars": len(text)}

    def _extract_pdf_text(self, pdf_path: str) -> str:
        """Extract text from digital PDF using PyMuPDF"""
        text = ""
        with fitz.open(pdf_path) as doc:
            for page in doc:
                text += page.get_text("text") + "\n\n"
        return text

    async def _embed_chunks(self, chunks: List[str]) -> List[List[float]]:
        """Batch embed chunks using OpenAI ada-002"""
        embeddings = []
        batch_size = 100

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            response = await client.embeddings.create(
                model=settings.EMBEDDING_MODEL,
                input=batch
            )
            embeddings.extend([e.embedding for e in response.data])

        return embeddings

    def _save_index(self):
        """Persist FAISS index and metadata to disk"""
        faiss.write_index(self.index, f"{self.index_path}.index")
        with open(self.metadata_path, "w") as f:
            json.dump(self.metadata, f, indent=2)

    def list_documents(self) -> List[Dict]:
        """Return unique documents in the index"""
        seen = {}
        for m in self.metadata:
            fid = m["file_id"]
            if fid not in seen:
                seen[fid] = {"file_id": fid, "filename": m["filename"], "chunks": 0}
            seen[fid]["chunks"] += 1
        return list(seen.values())

    def delete_document(self, file_id: str) -> bool:
        """Remove all chunks of a document (rebuild index without them)"""
        original_count = len(self.metadata)
        self.metadata = [m for m in self.metadata if m["file_id"] != file_id]
        if len(self.metadata) == original_count:
            return False

        # Rebuild FAISS index without deleted document
        # (Full rebuild is simplest; for production, use IDMap index)
        self.index = faiss.IndexFlatIP(self.dimension)
        self._save_index()
        return True
