"""Step 4: validate converted Markdown."""
from __future__ import annotations

import re

from pydantic import BaseModel

from backend.utils.text_utils import numbers_in


class DocValidation(BaseModel):
    passed: bool
    checks: dict[str, bool]
    headings: int
    tables: int
    numbers_lost_in_cleanup: list[str] = []
    notes: list[str] = []


def validate_document(raw_md: str, clean_md: str, kind: str) -> DocValidation:
    notes: list[str] = []
    headings = len(re.findall(r"^#{1,6} ", clean_md, re.M))
    tables = len(re.findall(r"^\|(?:---\|)+\s*$", clean_md, re.M))
    raw_tables = len(re.findall(r"^\s*\|?\s*:?-{3,}", raw_md, re.M))
    raw_visible = re.sub(r"<!--.*?-->", "", raw_md, flags=re.S)  # converter comments are not content
    lost = sorted(numbers_in(raw_visible) - numbers_in(clean_md))[:50]
    text_chars = len(re.sub(r"[\s|#\-*_]", "", clean_md))

    checks = {
        "text_extracted": text_chars > 0,
        "tables_preserved": tables >= raw_tables,
        "numbers_preserved": not lost,
    }
    if kind in {"xlsx", "csv"}:
        checks["has_table"] = tables > 0
    if kind in {"docx", "pdf", "pptx"} and headings == 0:
        notes.append("No headings detected: the document may be unstructured or headings were not tagged as such.")
    if text_chars < 20:
        notes.append("Very little text was extracted; the file may be scanned/image-based.")
    return DocValidation(passed=all(checks.values()), checks=checks, headings=headings, tables=tables,
                         numbers_lost_in_cleanup=lost, notes=notes)
