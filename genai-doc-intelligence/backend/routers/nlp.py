"""
Router: NLP Tasks
- Named Entity Recognition (NER) using BERT
- Sentiment Analysis using DistilBERT
- Text Classification using fine-tuned DistilBERT
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional

from services.nlp_service import NLPService

router = APIRouter()
nlp_service = NLPService()


class TextRequest(BaseModel):
    text: str
    file_id: Optional[str] = None  # If provided, run NLP on full document


class NERResponse(BaseModel):
    entities: List[dict]   # [{word, entity_type, confidence, start, end}]
    processing_time_ms: float


class SentimentResponse(BaseModel):
    label: str             # POSITIVE / NEGATIVE / NEUTRAL
    confidence: float
    scores: dict


class ClassificationResponse(BaseModel):
    predicted_class: str
    confidence: float
    all_scores: dict


@router.post("/ner", response_model=NERResponse)
async def named_entity_recognition(request: TextRequest):
    """
    Extract named entities from text using BERT-large fine-tuned on CoNLL-2003.
    Entities: PERSON, ORG, LOC, MISC
    """
    if len(request.text) < 5:
        raise HTTPException(status_code=400, detail="Text too short")

    result = await nlp_service.extract_entities(request.text)
    return result


@router.post("/sentiment", response_model=SentimentResponse)
async def sentiment_analysis(request: TextRequest):
    """
    Predict sentiment using DistilBERT fine-tuned on SST-2.
    Returns POSITIVE / NEGATIVE with confidence scores.
    """
    result = await nlp_service.analyze_sentiment(request.text)
    return result


@router.post("/classify", response_model=ClassificationResponse)
async def classify_document(request: TextRequest):
    """
    Classify document into categories using locally fine-tuned DistilBERT.
    Categories: Legal, Finance, Medical, Technical, News, Other
    """
    result = await nlp_service.classify_text(request.text)
    return result


@router.post("/full-analysis")
async def full_nlp_analysis(request: TextRequest):
    """
    Run all NLP tasks (NER + Sentiment + Classification) in one call.
    """
    ner = await nlp_service.extract_entities(request.text)
    sentiment = await nlp_service.analyze_sentiment(request.text)
    classification = await nlp_service.classify_text(request.text)

    return {
        "ner": ner,
        "sentiment": sentiment,
        "classification": classification
    }
