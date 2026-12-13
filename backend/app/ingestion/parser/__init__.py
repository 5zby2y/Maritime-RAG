"""Public parser entry points."""

from .engine import (
    PARSER_VERSION,
    collect_pdfs,
    main,
    parse_pdf,
    process_pdf,
    process_pdf_batch,
)
from .quality import evaluate_page_complexity
from .types import ParsedDocument, ParsedPage, ParserConfig

__all__ = [
    "PARSER_VERSION",
    "ParsedDocument",
    "ParsedPage",
    "ParserConfig",
    "collect_pdfs",
    "evaluate_page_complexity",
    "main",
    "parse_pdf",
    "process_pdf",
    "process_pdf_batch",
]
