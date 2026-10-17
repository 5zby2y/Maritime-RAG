"""Share the src/ functional folders with tests started from the project root."""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(SRC))
import runtime  # noqa: F401  Adds common/ingestion/storage/rag/evaluation/tools/ui.

PROJECT_ROOT = SRC.parent
