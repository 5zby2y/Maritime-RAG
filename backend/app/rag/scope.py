"""Resolve explicit titles, document IDs and publication versions."""

import re

from .query_rewrite import (
    has_multiple_document_references,
    is_comparison_question,
    match_query_documents,
)


def _matches_version_label(label: str, query: str) -> bool:
    escaped = re.escape(label.strip())
    if not escaped:
        return False
    # Avoid ASCII alphanumeric/dot prefix overlap (e.g. "202" matching "2020", "2.0" matching "2.0.1").
    return bool(
        re.search(rf"(?<![A-Za-z0-9.]){escaped}(?![A-Za-z0-9.])", query, re.IGNORECASE)
    )


def auto_scope(
    query: str, catalog: list[dict]
) -> tuple[list[dict], str | None, str | None]:
    matched = match_query_documents(query, catalog)
    if (
        not matched
        or is_comparison_question(query)
        or has_multiple_document_references(query)
    ):
        return matched, None, None
    logical_ids = {doc["logical_document_id"] for doc in matched}
    if len(logical_ids) != 1:
        return matched, None, None
    versions = [d for d in catalog if d["logical_document_id"] in logical_ids]
    labels = [
        d
        for d in matched
        if d.get("version_label")
        and _matches_version_label(str(d["version_label"]), query)
    ]
    if len(labels) == 1:
        return matched, labels[0]["version_id"], "explicit_version"
    if len(versions) == 1:
        return matched, versions[0]["version_id"], "explicit_document_name"
    current = [d for d in versions if d["publication_status"] == "current"]
    if len(current) == 1:
        return matched, current[0]["version_id"], "verified_current_version"
    return matched, next(iter(logical_ids)), "all_versions_status_uncertain"
