from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    ai_engine_host: str = "0.0.0.0"
    ai_engine_port: int = 8100
    models_dir: Path = Path("/app/models")
    taxonomy_dir: Path = Path("/app/config/taxonomy")
    neutral_confidence_threshold: float = 0.65
    classification_gap_threshold: float = 0.04
    # GTE-multilingual-base: 8192-token context — required for long transcripts.
    # Padding is "longest" (pads only to the longest in the batch).
    # Runtime computes effective_max_length = embedding_max_length // batch_size.
    embedding_max_length: int = 8192
    # Sentiment models (cardiffnlp/savasy) are capped at 512 tokens.
    sentiment_max_length: int = 512
    # Maximum items per /ai/analyze/batch request.
    # Token budget: num_items * effective_max_length <= 8192 for GTE.
    max_batch_items: int = 16
    # Client-side request timeout (seconds) — NOT enforced server-side.
    # Must match the httpx timeout configured in OASIS ai_client.py.
    # Serves as the authoritative timeout contract between caller and this
    # service.  The server relies on the caller to abort long requests.
    client_timeout_seconds: float = 120.0

    model_config = {"env_prefix": "", "case_sensitive": False}


settings = Settings()
