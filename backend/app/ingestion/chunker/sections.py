"""Track section paths and bibliography boundaries across PDF pages."""

import re
from dataclasses import dataclass, field

_NUMBERED = re.compile(r"^\s*(\d+(?:\.\d+)*)\.?\s*(?=[^\W\d_])")


def _is_references(text: str) -> bool:
    return bool(
        re.fullmatch(
            r"(?:\d+(?:\.\d+)*(?:\.\s*|\s+))?(?:references|bibliography|参考文献)\s*[:：]?",
            text.strip(),
            re.IGNORECASE,
        )
    )


def _is_appendix(heading):
    # Explicit back-matter headings may follow a bibliography. A citation
    # mistakenly marked as a heading must never reset bibliography state.
    return bool(
        re.match(
            r"^(?:Appendix|Appendices|Annex|Supplementary (?:material|data|information)|附\s*录)(?:\s|[.:：]|$)",
            heading,
            re.IGNORECASE,
        )
    )


def _is_bare_appendix_label(heading: str) -> bool:
    return bool(
        re.fullmatch(
            r"(?:附\s*录|Appendix|Annex)\s*(?:[一二三四五六七八九十百千万\d]+|[IVXLCDM]+|[A-Z])",
            heading.strip(),
            re.IGNORECASE,
        )
    )


def _is_appendix_subtitle(text: str) -> bool:
    stripped = text.strip()
    return (
        2 <= len(stripped) <= 45
        and "\n" not in stripped
        and not re.search(r"[。；！？!?]", stripped)
        and not re.match(
            r"^(?:\d+[.．、]|[（(][a-zA-ZivxIVX一二三四五六七八九十\d]+[）)])",
            stripped,
        )
    )


@dataclass
class SectionState:
    include_references: bool
    path: tuple[str, ...] = ()
    levels: dict[int, str] = field(default_factory=dict)
    pending_appendix: int | None = None
    in_references: bool = False

    @property
    def visible(self) -> bool:
        return not self.in_references or self.include_references

    def keep_plain_line(self, text: str) -> bool:
        """Sidecars without positions provide only standalone heading lines."""
        if _is_references(text):
            self.in_references = True
        elif self.in_references and _is_appendix(text):
            self.in_references = False
        else:
            return self.visible
        self.path = (text,)
        return False

    def _set_level(self, depth: int, text: str) -> None:
        self.levels = {k: v for k, v in self.levels.items() if k < depth}
        self.levels[depth] = text
        self.path = tuple(self.levels.values())

    def _heading(self, text: str, depth: int | None) -> None:
        self.pending_appendix = None
        if isinstance(depth, int) and 1 <= depth <= 6:
            self._set_level(depth, text)
            if _is_bare_appendix_label(text):
                self.pending_appendix = depth
            return

        # Numbered subsections retain their non-numeric legal parent, if any.
        match = _NUMBERED.match(text)
        if match:
            level = len(match.group(1).split("."))
            parents = [k for k, v in self.levels.items() if not re.match(r"^\d", v)]
            if parents:
                self._set_level(max(parents) + level, text)
                return
            numbered = [h for h in self.path if re.match(r"^\d", h)]
            self.path = (*numbered[: level - 1], text)
        else:
            self.path = (text,)
        self.levels.clear()
        if _is_bare_appendix_label(text):
            self.levels[1] = text
            self.pending_appendix = 1

    def consume(self, text: str, role: str, depth: int | None) -> str | None:
        """Return a content role, consuming headings and excluded blocks here."""
        if role in {"header", "footer", "masthead"}:
            return None
        if _is_references(text):
            self.in_references = True
            self.pending_appendix = None
            self.path = (text,)
            return None
        if role == "title":
            return None
        if self.in_references:
            if role == "heading" and _is_appendix(text):
                self.in_references = False
            elif not self.include_references:
                return None
            elif role == "heading":
                role = "body"
        if role == "heading":
            self._heading(text, depth)
            return None
        target, self.pending_appendix = self.pending_appendix, None
        if target in self.levels and role == "body" and _is_appendix_subtitle(text):
            self.levels[target] += f" - {text}"
            self.path = tuple(self.levels.values())
            return None
        return role
