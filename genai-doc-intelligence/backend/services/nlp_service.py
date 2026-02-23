"""
Service: NLP Tasks
NER, Sentiment Analysis, Text Classification using HuggingFace Transformers
"""

import time
import asyncio
from typing import Dict, List
from functools import lru_cache

from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import torch

from config import settings


class NLPService:
    def __init__(self):
        self._ner_pipeline = None
        self._sentiment_pipeline = None
        self._classification_pipeline = None

    @property
    def ner(self):
        """Lazy-load NER pipeline (BERT-large on CoNLL-2003)"""
        if self._ner_pipeline is None:
            self._ner_pipeline = pipeline(
                "ner",
                model=settings.NER_MODEL,
                aggregation_strategy="simple",   # Merge subword tokens
                device=0 if torch.cuda.is_available() else -1
            )
        return self._ner_pipeline

    @property
    def sentiment(self):
        """Lazy-load Sentiment pipeline (DistilBERT fine-tuned on SST-2)"""
        if self._sentiment_pipeline is None:
            self._sentiment_pipeline = pipeline(
                "sentiment-analysis",
                model=settings.SENTIMENT_MODEL,
                device=0 if torch.cuda.is_available() else -1
            )
        return self._sentiment_pipeline

    @property
    def classifier(self):
        """Lazy-load custom fine-tuned DistilBERT classification pipeline"""
        if self._classification_pipeline is None:
            # Fall back to zero-shot if fine-tuned model doesn't exist yet
            try:
                self._classification_pipeline = pipeline(
                    "text-classification",
                    model=settings.CLASSIFICATION_MODEL,
                    device=0 if torch.cuda.is_available() else -1
                )
            except Exception:
                # Zero-shot fallback using BART
                self._classification_pipeline = pipeline(
                    "zero-shot-classification",
                    model="facebook/bart-large-mnli",
                    device=0 if torch.cuda.is_available() else -1
                )
        return self._classification_pipeline

    DOCUMENT_CLASSES = ["Legal", "Finance", "Medical", "Technical", "News", "Other"]

    async def extract_entities(self, text: str) -> Dict:
        """Run NER and return structured entity list"""
        start = time.time()
        loop = asyncio.get_event_loop()

        # Run in thread pool to avoid blocking async loop
        raw = await loop.run_in_executor(None, lambda: self.ner(text[:512]))

        entities = [
            {
                "word": e["word"],
                "entity_type": e["entity_group"],
                "confidence": round(e["score"], 4),
                "start": e["start"],
                "end": e["end"]
            }
            for e in raw
        ]

        return {
            "entities": entities,
            "processing_time_ms": round((time.time() - start) * 1000, 2)
        }

    async def analyze_sentiment(self, text: str) -> Dict:
        """Run sentiment analysis"""
        loop = asyncio.get_event_loop()
        raw = await loop.run_in_executor(None, lambda: self.sentiment(text[:512]))
        result = raw[0]

        return {
            "label": result["label"],
            "confidence": round(result["score"], 4),
            "scores": {
                "POSITIVE": round(result["score"] if result["label"] == "POSITIVE" else 1 - result["score"], 4),
                "NEGATIVE": round(result["score"] if result["label"] == "NEGATIVE" else 1 - result["score"], 4)
            }
        }

    async def classify_text(self, text: str) -> Dict:
        """Classify document type"""
        loop = asyncio.get_event_loop()

        # Zero-shot classification (works without fine-tuned model)
        raw = await loop.run_in_executor(
            None,
            lambda: self.classifier(text[:512], candidate_labels=self.DOCUMENT_CLASSES)
        )

        if isinstance(raw, dict) and "labels" in raw:
            # Zero-shot output
            scores = dict(zip(raw["labels"], [round(s, 4) for s in raw["scores"]]))
            top = raw["labels"][0]
            confidence = raw["scores"][0]
        else:
            # Fine-tuned model output
            top = raw[0]["label"]
            confidence = raw[0]["score"]
            scores = {top: round(confidence, 4)}

        return {
            "predicted_class": top,
            "confidence": round(confidence, 4),
            "all_scores": scores
        }
