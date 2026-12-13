"""Compatibility imports for scripts using the original PDF asset API."""

from .parsing.images import (
    ImageAsset,
    asset_insertions,
    export_document_assets,
    image_markdown,
)
from .parsing.ruled_tables import (
    TableLines,
    extract_grouped_rows,
    extract_ruled_rows,
    ruled_regions,
    text_lines,
)
from .parsing.tables import NativeTable, extract_native_tables

__all__ = [
    "ImageAsset",
    "NativeTable",
    "TableLines",
    "asset_insertions",
    "export_document_assets",
    "extract_grouped_rows",
    "extract_native_tables",
    "extract_ruled_rows",
    "image_markdown",
    "ruled_regions",
    "text_lines",
]
