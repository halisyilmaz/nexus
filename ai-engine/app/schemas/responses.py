from pydantic import BaseModel


class SentimentResult(BaseModel):
    label: str
    score: float
    confidence: float


class CategoryScore(BaseModel):
    name: str
    score: float


class ClassificationResult(BaseModel):
    primary_category: str | None
    secondary_category: str | None
    primary_score: float | None
    secondary_score: float | None
    top_primaries: list[CategoryScore]
    top_secondaries: list[CategoryScore]
    moods: list[CategoryScore]
    primary_mood: str | None


class AnalyzeResponse(BaseModel):
    sentiment: SentimentResult
    classification: ClassificationResult
    embedding: list[float]


class EmbedResponse(BaseModel):
    embedding: list[float]


class AnalyzeBatchResponse(BaseModel):
    results: list[AnalyzeResponse]


class EmbedBatchResponse(BaseModel):
    embeddings: list[list[float]]


class HealthResponse(BaseModel):
    status: str
    models_loaded: list[str]
    taxonomy_loaded: bool
    memory_mb: float
