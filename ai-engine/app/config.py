from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    ai_engine_host: str = "0.0.0.0"
    ai_engine_port: int = 8100
    models_dir: Path = Path("/app/models")
    taxonomy_dir: Path = Path("/app/config/taxonomy")
    neutral_confidence_threshold: float = 0.65
    classification_gap_threshold: float = 0.04

    model_config = {"env_prefix": "", "case_sensitive": False}


settings = Settings()
