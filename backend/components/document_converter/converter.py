"""Step 2: conversion to Markdown.

Backends (pluggable):
* MarkItDown (default) for PDF/DOCX/PPTX/XLSX/CSV/HTML/TXT.
* Docling (optional, `pip install docling`) for complex PDFs: layouts, tables,
  figures. Used when requested with backend="docling" or backend="auto" on PDFs
  whose MarkItDown output looks table-poor.
* Images: OCR only if Docling (with OCR) is installed; otherwise we report that
  image content cannot be extracted rather than pretending.
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field

from backend.core.exceptions import ConversionFailed
from backend.core.logging import get_logger

log = get_logger("document.converter")


@dataclass
class ConversionOutput:
    markdown: str
    backend: str
    warnings: list[str] = field(default_factory=list)


def docling_available() -> bool:
    try:
        import docling  # noqa: F401

        return True
    except ImportError:
        return False


def _with_tempfile(data: bytes, suffix: str, fn):
    fd, path = tempfile.mkstemp(suffix=f".{suffix}", prefix="mindshift_")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        return fn(path)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _markitdown(data: bytes, kind: str) -> str:
    from markitdown import MarkItDown

    md = MarkItDown(enable_plugins=False)
    return _with_tempfile(data, kind, lambda p: md.convert(p).text_content or "")


def _docling(data: bytes, kind: str) -> str:
    from docling.document_converter import DocumentConverter

    return _with_tempfile(data, kind, lambda p: DocumentConverter().convert(p).document.export_to_markdown())


def convert(data: bytes, kind: str, backend: str = "auto") -> ConversionOutput:
    warnings: list[str] = []

    if kind in {"png", "jpg"}:
        if docling_available():
            try:
                return ConversionOutput(_docling(data, kind), "docling-ocr")
            except Exception as exc:  # pragma: no cover - depends on optional install
                raise ConversionFailed(f"OCR failed: {type(exc).__name__}") from exc
        raise ConversionFailed("Image OCR requires the optional 'docling' package (pip install docling). "
                               "No text was extracted from this image.")

    if kind in {"txt", "md"}:
        return ConversionOutput(data.decode("utf-8", errors="replace"), "plain-text")

    if backend == "docling" or (backend == "auto" and kind == "pdf" and docling_available()):
        try:
            return ConversionOutput(_docling(data, kind), "docling")
        except Exception as exc:
            warnings.append(f"Docling failed ({type(exc).__name__}); fell back to MarkItDown.")

    try:
        text = _markitdown(data, kind)
    except Exception as exc:
        log.warning("MarkItDown failed for kind=%s: %s", kind, type(exc).__name__)
        raise ConversionFailed(f"Could not convert the {kind.upper()} file (corrupted or unreadable): {type(exc).__name__}") from exc

    if kind in {"pdf", "docx", "pptx", "xlsx"} and (text.lstrip().startswith(("%PDF", "PK\x03\x04")) or "\x00" in text):
        raise ConversionFailed(f"Could not convert the {kind.upper()} file: it appears corrupted (no readable structure).")
    if kind == "pdf":
        warnings.append("Images, charts and diagrams inside PDFs are not converted; only their text layer is extracted.")
    if kind == "pptx":
        warnings.append("Slide images and diagrams are not converted; only text, tables and notes are extracted.")
    return ConversionOutput(text, "markitdown", warnings)
