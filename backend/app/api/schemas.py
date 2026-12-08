"""Validated HTTP request models."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr

Identifier = Annotated[StrictStr, Field(min_length=1, max_length=128)]


class AnswerOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: StrictStr = ""
    thinking: StrictBool = False
    web_search: StrictBool = True
    skills: list[StrictStr] = Field(default_factory=list, max_length=3)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session: Identifier
    question: Annotated[StrictStr, Field(min_length=1, max_length=2000)]
    request_id: Identifier | None = None
    options: AnswerOptions | None = None


class SessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session: Identifier


class CancelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    job: Identifier


class ApprovalDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    approved: StrictBool
    reason: Annotated[StrictStr, Field(max_length=500)] = ""


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=100)
    strategy: Literal["hybrid", "dense", "lexical"] | None = None
    source_file: str | None = None
    neighbor_window: int = Field(default=1, ge=0, le=3)
