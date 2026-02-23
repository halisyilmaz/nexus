from typing import Annotated

from pydantic import BaseModel, Field

_Text = Annotated[str, Field(min_length=1, max_length=50000)]


class AnalyzeBatchItem(BaseModel):
    text: _Text
    language: str = Field(default="en")
    primary_category_hint: str | None = Field(default=None)
    secondary_category_hint: str | None = Field(default=None)


class AnalyzeBatchRequest(BaseModel):
    # Capped at 16: token budget = embedding_max_length // len(items) for GTE.
    # At 16 items, each gets 512 tokens (same as sentiment models' hard cap).
    items: list[AnalyzeBatchItem] = Field(..., min_length=1, max_length=16)


class EmbedRequest(BaseModel):
    text: _Text


class EmbedBatchRequest(BaseModel):
    # Each item validated to _Text (1–50 000 chars). Capped at 16 matching
    # AnalyzeBatchRequest token budget.
    texts: list[_Text] = Field(..., min_length=1, max_length=16)
