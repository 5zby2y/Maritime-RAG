"""Load model settings once and apply per-question choices."""

from dataclasses import replace
import threading
from src.clients.deepseek_client import DeepSeekConfig


class ModelProvider:
    def __init__(self):
        self.model_config_lock = threading.Lock()
        self.model_config = None
        self.model_config_error = None

    def prepare(self):
        """Read local credentials and default model once, before serving chat."""
        with self.model_config_lock:
            if self.model_config is not None:
                return True
            try:
                self.model_config = DeepSeekConfig.load()
                self.model_config_error = None
            except Exception as exc:
                self.model_config_error = exc
                return False
        return True

    def select(self, options):
        if not self.prepare():
            raise RuntimeError(str(self.model_config_error)) from None
        base = self.model_config
        if not options["model"] and not options["thinking"]:
            return base
        return replace(
            base,
            model=options["model"] or base.model,
            thinking=options["thinking"],
        )

