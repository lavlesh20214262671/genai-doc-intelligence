"""
Service: RAG (Retrieval-Augmented Generation)
1. Embed query → 2. FAISS similarity search → 3. Build prompt → 4. GPT-4 answer
"""

import time
import json
import os
import asyncio
from typing import List, Optional, Dict

import faiss
import numpy as np
from openai import AsyncOpenAI

from config import settings

client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)


class RAGService:
    def __init__(self):
        self.index_path = settings.FAISS_INDEX_PATH
        self.metadata_path = f"{self.index_path}_metadata.json"
        self.dimension = 1536

        self._load_index()

    def _load_index(self):
        if os.path.exists(f"{self.index_path}.index"):
            self.index = faiss.read_index(f"{self.index_path}.index")
            with open(self.metadata_path, "r") as f:
                self.metadata = json.load(f)
        else:
            self.index = faiss.IndexFlatIP(self.dimension)
            self.metadata = []

    async def answer(self, query: str, file_id: Optional[str], top_k: int, temperature: float) -> Dict:
        """Full RAG pipeline"""
        start = time.time()

        # Step 1: Embed query
        resp = await client.embeddings.create(
            model=settings.EMBEDDING_MODEL,
            input=[query]
        )
        query_vec = np.array([resp.data[0].embedding], dtype=np.float32)
        faiss.normalize_L2(query_vec)

        # Step 2: FAISS similarity search
        scores, indices = self.index.search(query_vec, top_k * 3)  # Over-fetch then filter

        # Step 3: Filter by file_id if provided
        sources = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.metadata[idx]
            if file_id and chunk["file_id"] != file_id:
                continue
            sources.append({**chunk, "similarity_score": float(score)})
            if len(sources) >= top_k:
                break

        # Step 4: Build context prompt
        context = "\n\n---\n\n".join([s["text"] for s in sources])
        prompt = f"""You are an intelligent document assistant. Answer the question using ONLY the provided context.
If the answer is not in the context, say "I couldn't find this information in the document."

Context:
{context}

Question: {query}

Answer:"""

        # Step 5: GPT-4 answer generation
        completion = await client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=settings.MAX_TOKENS
        )

        latency = (time.time() - start) * 1000

        return {
            "answer": completion.choices[0].message.content,
            "sources": sources,
            "tokens_used": completion.usage.total_tokens,
            "latency_ms": round(latency, 2)
        }

    async def summarize(self, file_id: str, style: str) -> str:
        """Summarize a document using map-reduce approach"""
        # Gather all chunks for this document
        chunks = [m["text"] for m in self.metadata if m["file_id"] == file_id]
        if not chunks:
            return "Document not found or no content indexed."

        # Map: Summarize each chunk
        style_instruction = {
            "concise": "in 2-3 sentences",
            "detailed": "in a comprehensive paragraph",
            "bullet_points": "as 5-7 bullet points"
        }[style]

        chunk_summaries = []
        for chunk in chunks[:20]:   # Limit to first 20 chunks for speed
            resp = await client.chat.completions.create(
                model=settings.LLM_MODEL,
                messages=[{
                    "role": "user",
                    "content": f"Summarize the following text {style_instruction}:\n\n{chunk}"
                }],
                max_tokens=300
            )
            chunk_summaries.append(resp.choices[0].message.content)

        # Reduce: Combine chunk summaries into final summary
        combined = "\n\n".join(chunk_summaries)
        final_resp = await client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=[{
                "role": "user",
                "content": f"Combine these partial summaries into a single cohesive summary {style_instruction}:\n\n{combined}"
            }],
            max_tokens=600
        )
        return final_resp.choices[0].message.content
