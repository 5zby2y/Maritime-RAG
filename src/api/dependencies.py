"""Resolve application services from the running FastAPI application."""

from fastapi import Request
from src.services.chat_service import ChatService


def get_chat_service(request: Request) -> ChatService:
    return request.app.state.chat
