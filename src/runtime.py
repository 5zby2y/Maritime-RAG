"""Project paths and imports for the command-line scripts.

Import this module before importing a sibling functional module. Keeping this
bootstrap small also preserves direct execution of files from PyCharm.
"""

import sys
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SOURCE_ROOT.parent
SOURCE_FOLDERS = ("common", "ingestion", "storage", "rag", "tools", "ui")
sys.path[:0] = [
    str(SOURCE_ROOT / folder)
    for folder in SOURCE_FOLDERS
    if str(SOURCE_ROOT / folder) not in sys.path
]
