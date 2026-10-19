"""Project settings, read from environment variables (prefix CA_) or the .env file."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EVAL_DIR = PROJECT_ROOT / "eval"
RESULTS_DIR = PROJECT_ROOT / "results"  # benchmark tables: numbers only, committed


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CA_", env_file=PROJECT_ROOT / ".env", extra="ignore"
    )

    # Inference servers (both OpenAI-compatible)
    ollama_base_url: str = "http://localhost:11434/v1"
    vllm_base_url: str = "http://localhost:8000/v1"

    # Vector database
    qdrant_url: str = "http://localhost:6333"

    # Default models (the benchmark will loop over several)
    embedding_model: str = "nomic-embed-text"
    # chunk sizes are counted with this tokenizer (BERT WordPiece, as nomic-embed-text uses)
    tokenizer: str = "bert-base-uncased"
    llm_model: str = "qwen2.5:3b"


settings = Settings()
