"""
Router: RAG-based Question Answering
Retrieves relevant document chunks via FAISS, then generates answers using GPT-4
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional, List

from services.rag_service import RAGService

router = APIRouter()
rag_service = RAGService()


class QueryRequest(BaseModel):
    query: str
    file_id: Optional[str] = None   # If None, searches across all documents
    top_k: int = 5
    temperature: float = 0.2


class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    tokens_used: int
    latency_ms: float


@router.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    """
    RAG Pipeline:
    1. Embed user query using OpenAI text-embedding-ada-002
    2. Similarity search in FAISS to retrieve top_k relevant chunks
    3. Build prompt with retrieved context
    4. Generate answer using GPT-4
    5. Return answer + source chunks
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    result = await rag_service.answer(
        query=request.query,
        file_id=request.file_id,
        top_k=request.top_k,
        temperature=request.temperature
    )
    return result


@router.post("/summarize")
async def summarize_document(file_id: str, style: str = "concise"):
    """
    Summarize an entire document using map-reduce chain.
    style: 'concise' | 'detailed' | 'bullet_points'
    """
    if style not in ["concise", "detailed", "bullet_points"]:
        raise HTTPException(status_code=400, detail="Invalid style")

    summary = await rag_service.summarize(file_id=file_id, style=style)
    return {"file_id": file_id, "summary": summary, "style": style}
