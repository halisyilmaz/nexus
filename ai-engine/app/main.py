import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import settings
from app.models.loader import load_all
from app.services.embedding import embed_texts
from app.taxonomy import load_taxonomy, compute_taxonomy_embeddings
from app.routers import ai, health

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting AI Engine...")
    try:
        load_all(settings.models_dir)
    except Exception as e:
        logger.error(f"Failed to load models at startup: {e}. AI Engine will start with limited functionality.")

    try:
        load_taxonomy(settings.taxonomy_dir)
        compute_taxonomy_embeddings(embed_texts)
    except Exception as e:
        logger.error(f"Failed to load taxonomy: {e}")

    logger.info("AI Engine ready.")
    yield
    logger.info("AI Engine shutting down.")


app = FastAPI(
    title="OASIS AI Engine",
    version="4.0.0",
    lifespan=lifespan,
)

app.include_router(ai.router)
app.include_router(health.router)
