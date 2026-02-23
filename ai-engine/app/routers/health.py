import psutil
from fastapi import APIRouter

from app.models.loader import loaded_models
from app.schemas.responses import HealthResponse
from app.taxonomy import get_primary_embeddings

router = APIRouter(prefix="/ai", tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health():
    """Return health status with loaded models, taxonomy state, and memory usage."""
    process = psutil.Process()
    memory_mb = process.memory_info().rss / (1024 * 1024)

    return HealthResponse(
        status="ok",
        models_loaded=loaded_models(),
        taxonomy_loaded=get_primary_embeddings() is not None,
        memory_mb=round(memory_mb, 1),
    )
