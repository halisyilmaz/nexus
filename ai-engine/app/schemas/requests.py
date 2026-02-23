from pydantic import BaseModel, Field


class AnalyzeBatchItem(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)
    language: str = Field(..., pattern="^(en|tr)$")
    primary_category_hint: str | None = Field(default=None)
    secondary_category_hint: str | None = Field(default=None)


class AnalyzeBatchRequest(BaseModel):
    items: list[AnalyzeBatchItem] = Field(..., min_length=1, max_length=25)


class EmbedRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)
    is_query: bool = Field(default=False)


class EmbedBatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=25)
    is_query: bool = Field(default=False)
