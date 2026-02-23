from typing import Annotated

from pydantic import BaseModel, Field

_Text = Annotated[str, Field(min_length=1, max_length=50000)]


class AnalyzeBatchItem(BaseModel):
    text: _Text
    language: str = Field(default="en")
    primary_category_hint: str | None = Field(default=None)
    secondary_category_hint: str | None = Field(default=None)


class AnalyzeBatchRequest(BaseModel):
    # Capped at 10 to bound peak RAM on Pi 5 when processing 8192-token inputs.
    items: list[AnalyzeBatchItem] = Field(..., min_length=1, max_length=10)


class EmbedRequest(BaseModel):
    text: _Text


class EmbedBatchRequest(BaseModel):
    # Each item validated to _Text (1–50 000 chars). Capped at 10 for the same
    # memory budget reason as AnalyzeBatchRequest.
    texts: list[_Text] = Field(..., min_length=1, max_length=10)
