"""Allow ordinary scripts in functional folders to share imports."""
import sys
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(SOURCE_ROOT / folder) for folder in
               ('common', 'ingestion', 'storage', 'rag', 'evaluation', 'tools', 'ui')]
