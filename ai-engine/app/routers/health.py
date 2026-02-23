import psutil
from fastapi import APIRouter

from app.models.loader import loaded_models
from app.schemas.responses import HealthResponse

router = APIRouter(prefix="/ai", tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health():
    """Return health status with loaded models and memory usage."""
    process = psutil.Process()
    memory_mb = process.memory_info().rss / (1024 * 1024)

    return HealthResponse(
        status="ok",
        models_loaded=loaded_models(),
        memory_mb=round(memory_mb, 1),
    )
