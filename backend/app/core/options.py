"""Answer settings shared by HTTP requests, jobs and the agent."""

from __future__ import annotations

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictStr,
    field_validator,
)

from .exceptions import AppError

MAX_SELECTED_SKILLS = 3
CHAT_MODELS = (
    ("", "默认模型"),
    ("deepseek-flash", "DeepSeek Flash"),
    ("deepseek-v4-pro", "DeepSeek V4 Pro"),
)


class AnswerOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: StrictStr = ""
    thinking: StrictBool = False
    web_search: StrictBool = True
    skills: list[StrictStr] = Field(
        default_factory=list, max_length=MAX_SELECTED_SKILLS
    )

    @field_validator("model")
    @classmethod
    def supported_model(cls, model: str) -> str:
        if model not in dict(CHAT_MODELS):
            raise AppError("请选择列表中的模型")
        return model

    @field_validator("skills")
    @classmethod
    def unique_skills(cls, skills: list[str]) -> list[str]:
        return list(dict.fromkeys(name for item in skills if (name := item.strip())))

    @classmethod
    def from_input(cls, value: AnswerOptions | dict | None) -> AnswerOptions:
        """Direct Python callers can supply a dict. HTTP jobs already have a validated model."""
        if isinstance(value, cls):
            return value
        return cls.model_validate({} if value is None else value)
