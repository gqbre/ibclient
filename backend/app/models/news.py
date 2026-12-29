from typing import Annotated

from pydantic import BaseModel, Field

from app.models.common import Symbol

Headline = Annotated[str, Field(min_length=1, max_length=500)]


class ToneRequest(BaseModel):
    headlines: list[Headline] = Field(min_length=1, max_length=64)


class SecondLookRequest(BaseModel):
    symbol: Symbol
    company: str = Field(max_length=100)
    headline: Headline
    tone: float = Field(ge=-1, le=1)
    holding: str = Field(min_length=1, max_length=200)  # what the rule does after it buys
    price: float | None = None
    price_then: float | None = None
    prev_close: float | None = None
