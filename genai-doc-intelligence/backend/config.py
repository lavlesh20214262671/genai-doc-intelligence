"""
Configuration & Environment Settings
"""

from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    OPENAI_API_KEY: str = ""
    HUGGINGFACE_TOKEN: str = ""
    FAISS_INDEX_PATH: str = "./data/faiss_index"
    UPLOAD_DIR: str = "./data/uploads"
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 64
    EMBEDDING_MODEL: str = "text-embedding-ada-002"         # OpenAI embeddings
    LLM_MODEL: str = "gpt-4o-mini"                          # GPT model
    NER_MODEL: str = "dbmdz/bert-large-cased-finetuned-conll03-english"
    SENTIMENT_MODEL: str = "distilbert-base-uncased-finetuned-sst-2-english"
    CLASSIFICATION_MODEL: str = "./models/distilbert-finetuned"  # fine-tuned locally
    MAX_TOKENS: int = 1024
    TOP_K_RETRIEVAL: int = 5

    class Config:
        env_file = ".env"


@lru_cache()
def get_settings():
    return Settings()


settings = get_settings()
