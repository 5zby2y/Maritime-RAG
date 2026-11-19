"""Validated HTTP request models for the chat API."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictStr


class AnswerOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: StrictStr = ""
    thinking: StrictBool = False
    web_search: StrictBool = True


Identifier = Annotated[StrictStr, Field(min_length=1, max_length=128)]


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

