"""FastAPI entry point: python main.py or uvicorn main:app."""

from src.api.app import app, main  # noqa: F401 - expose app for ASGI servers


if __name__ == "__main__":
    main()
