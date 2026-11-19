"""Health and supported answer settings."""

from fastapi import APIRouter
from src.clients.deepseek_client import CHAT_MODELS

router = APIRouter(prefix="/api", tags=["System"])


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/options")
def options():
    return {"models": [{"id": key, "label": label} for key, label in CHAT_MODELS]}
