"""Path-traversal protection and filename sanitisation."""
from __future__ import annotations

import re
from pathlib import Path

from backend.core.exceptions import UnsafePath

_SLUG_RE = re.compile(r"[^a-z0-9_-]+")


def slugify(name: str, max_len: int = 64) -> str:
    slug = _SLUG_RE.sub("-", name.strip().lower()).strip("-")
    if not slug:
        raise UnsafePath("Name is empty after sanitisation.")
    return slug[:max_len]


def safe_join(base: Path, *parts: str) -> Path:
    """Join parts under base and refuse anything that escapes it."""
    base_resolved = base.resolve()
    candidate = base_resolved.joinpath(*parts).resolve()
    if candidate != base_resolved and base_resolved not in candidate.parents:
        raise UnsafePath(f"Path escapes the allowed directory: {'/'.join(parts)}")
    return candidate


def sanitize_filename(filename: str | None) -> str:
    name = Path(filename or "upload").name  # strip any directory components
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:128]
    return name or "upload"
