"""Compatibility launcher: python main.py or uvicorn main:app."""

from backend.app.main import main, app

__all__ = ["app", "main"]

if __name__ == "__main__":
    main()
