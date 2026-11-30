"""PDF text cleanup and CJK paragraph reflow.

PDF extractors emit one newline per *rendered* line, so a wrapped Chinese
paragraph arrives as a pile of short lines. Another common artefact is glyph
remapping: spaces come out as control characters (``\\x01``) and Chinese
characters as Kangxi radicals (``⽂档``), which break keyword matching.

Both are repaired here, before chunking.
"""

from __future__ import annotations

import re

from .text import CONTROL_RE, map_compat

_SENTENCE_END = "。！？!?；;"
_HEADING_RE = re.compile(
    r"^(\d+(\.\d+){0,3}[\s、.]|第[一二三四五六七八九十百0-9]+[章节条]"
    r"|[一二三四五六七八九十]+、|[（(][一二三四五六七八九十0-9]+[）)])"
)
_LIST_START_RE = re.compile(
    r"^(\d+(\.\d+)*[\.、)]|#|[-•·*●○▪◦]|第[一二三四五六七八九十百0-9]+[章节条]"
    r"|[（(]\d+[)）]|[①-⑳])"
)
_HEADING_MAX_LEN = 40


def clean_text(text: str) -> str:
    """Map control characters to spaces and repair compatibility glyphs."""
    text = CONTROL_RE.sub(" ", text)
    text = map_compat(text)
    return text.replace("\u00ad", "").replace("\u200b", "").replace("\ufeff", "")


def _join_lines(previous: str, line: str) -> str:
    if previous.endswith("-") and line[:1].isascii() and line[:1].islower():
        return previous[:-1] + line
    latin_previous = previous[-1:].isascii() and previous[-1:].isalnum()
    latin_next = line[:1].isascii() and line[:1].isalnum()
    return previous + (" " if latin_previous and latin_next else "") + line


def _ends_paragraph(previous: str) -> bool:
    if previous.endswith(tuple(_SENTENCE_END)):
        return True
    return bool(_HEADING_RE.match(previous)) and len(previous) <= _HEADING_MAX_LEN


def reflow(text: str) -> str:
    """Join soft line breaks back into paragraphs.

    A trailing space before the newline marks a real paragraph / table-row
    break (it survives from the PDF's word spacing), so those are kept.
    """
    lines: list[str] = []
    last_hard = True  # trailing space of the previous line marks a paragraph end

    for raw_line in text.split("\n"):
        hard = raw_line != raw_line.rstrip()
        line = raw_line.strip()
        if not line:
            if lines and lines[-1]:
                lines.append("")
            last_hard = True
            continue

        if (
            lines
            and lines[-1]
            and not last_hard
            and not _LIST_START_RE.match(line)
            and not _ends_paragraph(lines[-1])
        ):
            lines[-1] = _join_lines(lines[-1], line)
            last_hard = hard
            continue

        lines.append(line)
        last_hard = hard

    return "\n".join(lines).strip()
