"""Document Converter pipeline: detect -> convert -> clean -> validate."""
from __future__ import annotations

from pydantic import BaseModel

from backend.components.document_converter.cleaner import clean_markdown
from backend.components.document_converter.converter import convert
from backend.components.document_converter.detector import detect
from backend.components.document_converter.validator import DocValidation, validate_document
from backend.core.config import get_settings
from backend.core.exceptions import ConversionFailed, FileTooLarge
from backend.core.security import sanitize_filename
from backend.utils.token_counter import count_tokens, reduction_pct


class ConversionResult(BaseModel):
    filename: str
    detected_type: str
    extension_matches_content: bool
    backend: str
    markdown: str
    token_count: int
    raw_token_count: int
    cleanup_token_reduction_percentage: float
    token_count_method: str
    token_count_exact: bool
    conversion_status: str
    validation: DocValidation
    warnings: list[str] = []
    document_id: int | None = None  # set when the document was attached to a conversation
    conversation_id: str | None = None


def convert_document(data: bytes, filename: str, backend: str = "auto") -> ConversionResult:
    settings = get_settings()
    if len(data) > settings.max_upload_bytes:
        raise FileTooLarge(f"File exceeds the {settings.max_upload_mb:g} MB limit.")
    name = sanitize_filename(filename)
    detection = detect(data, name)
    out = convert(data, detection.kind, backend)
    warnings = list(out.warnings)
    if not detection.extension_matches:
        warnings.append(f"File extension '.{detection.extension}' does not match its content ({detection.kind}); content was used.")

    cleaned = clean_markdown(out.markdown)
    report = validate_document(out.markdown, cleaned, detection.kind)
    if not report.checks["text_extracted"]:
        raise ConversionFailed("No text could be extracted from the document (empty, scanned or image-only).",
                               {"warnings": warnings})
    if not report.checks["numbers_preserved"] or not report.checks["tables_preserved"]:
        # Cleanup must never lose data: fall back to the raw converter output.
        warnings.append("Cleanup changed table/number content; returning the raw conversion instead.")
        cleaned = out.markdown
        report = validate_document(out.markdown, cleaned, detection.kind)

    raw_c, clean_c = count_tokens(out.markdown), count_tokens(cleaned)
    return ConversionResult(
        filename=name, detected_type=detection.kind, extension_matches_content=detection.extension_matches,
        backend=out.backend, markdown=cleaned, token_count=clean_c.tokens, raw_token_count=raw_c.tokens,
        cleanup_token_reduction_percentage=reduction_pct(raw_c.tokens, clean_c.tokens),
        token_count_method=clean_c.method, token_count_exact=clean_c.exact,
        conversion_status="success" if report.passed else "partial",
        validation=report, warnings=warnings + report.notes,
    )
