"""Step 1: document type detection from file CONTENT (magic bytes), cross-checked with the extension."""
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass

from backend.core.exceptions import UnsupportedFileType

SUPPORTED = {"pdf", "docx", "pptx", "xlsx", "csv", "txt", "md", "html", "png", "jpg"}
_EXT_ALIASES = {"jpeg": "jpg", "markdown": "md", "htm": "html", "text": "txt"}


@dataclass(frozen=True)
class Detection:
    kind: str
    extension: str
    extension_matches: bool


def _zip_kind(data: bytes) -> str | None:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = set(zf.namelist())
    except zipfile.BadZipFile:
        return None
    if "[Content_Types].xml" not in names:
        return None
    if any(n.startswith("word/") for n in names):
        return "docx"
    if any(n.startswith("ppt/") for n in names):
        return "pptx"
    if any(n.startswith("xl/") for n in names):
        return "xlsx"
    return None


def _looks_like_text(data: bytes) -> bool:
    sample = data[:8192]
    if b"\x00" in sample:
        return False
    try:
        sample.decode("utf-8")
        return True
    except UnicodeDecodeError as exc:
        # a multi-byte char may be cut at the sample boundary
        return exc.start >= len(sample) - 4


def detect(data: bytes, filename: str) -> Detection:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    ext = _EXT_ALIASES.get(ext, ext)

    if not data:
        raise UnsupportedFileType("The uploaded file is empty.")

    kind: str | None = None
    if data.startswith(b"%PDF-"):
        kind = "pdf"
    elif data.startswith(b"\x89PNG\r\n\x1a\n"):
        kind = "png"
    elif data.startswith(b"\xff\xd8\xff"):
        kind = "jpg"
    elif data.startswith(b"PK\x03\x04"):
        kind = _zip_kind(data)
        if kind is None:
            raise UnsupportedFileType("ZIP-based file is not a valid DOCX, PPTX or XLSX document (corrupted or unsupported).")
    elif data.startswith(b"\xd0\xcf\x11\xe0"):
        raise UnsupportedFileType("Legacy Office formats (.doc/.ppt/.xls) are not supported; please save as .docx/.pptx/.xlsx.")
    elif _looks_like_text(data):
        head = data[:2048].decode("utf-8", errors="ignore").lstrip().lower()
        if head.startswith(("<!doctype html", "<html")):
            kind = "html"
        elif ext in {"csv", "md", "txt", "html"}:
            kind = ext  # text formats can't be told apart reliably by bytes; trust a text extension
        else:
            kind = "txt"

    if kind is None or kind not in SUPPORTED:
        raise UnsupportedFileType(f"Unsupported or unrecognised file content (extension '.{ext or '?'}').")
    return Detection(kind=kind, extension=ext, extension_matches=(ext == kind))
