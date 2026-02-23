from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    ai_engine_host: str = "0.0.0.0"
    ai_engine_port: int = 8100
    models_dir: Path = Path("/app/models")
    taxonomy_dir: Path = Path("/app/config/taxonomy")
    neutral_confidence_threshold: float = 0.65
    classification_gap_threshold: float = 0.04
    # Full 8192-token context enabled — required for long transcripts.
    # Padding is "longest" (pads only to the longest sequence in the batch),
    # NOT to max_length, so short-article batches remain memory-efficient.
    backbone_max_length: int = 8192
    # Client-side request timeout (seconds). Must match the httpx timeout
    # configured in OASIS ai_client.py. Serves as the authoritative timeout
    # contract between caller and this service.
    inference_timeout_seconds: float = 120.0

    model_config = {"env_prefix": "", "case_sensitive": False}


settings = Settings()
