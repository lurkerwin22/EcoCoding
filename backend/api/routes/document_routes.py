from typing import Literal

from fastapi import APIRouter, File, Form, UploadFile
from starlette.concurrency import run_in_threadpool

from backend.api.dependencies import get_store
from backend.components.document_converter.pipeline import ConversionResult, convert_document
from backend.core.config import get_settings
from backend.core.exceptions import FileTooLarge

router = APIRouter(prefix="/documents", tags=["Document Converter"])


@router.post("/convert", response_model=ConversionResult)
async def convert(file: UploadFile = File(...), backend: Literal["auto", "pdfplumber", "markitdown", "docling"] = Form("auto"),
                  conversation_id: str | None = Form(None, pattern=r"^[A-Za-z0-9_-]{1,64}$")) -> ConversionResult:
    """Convert PDF/DOCX/PPTX/XLSX/CSV/TXT/HTML (images with optional OCR) to clean Markdown.
    If `conversation_id` is given, the Markdown is attached to that conversation's context."""
    limit = get_settings().max_upload_bytes
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise FileTooLarge(f"File exceeds the {get_settings().max_upload_mb:g} MB limit.")
    result = await run_in_threadpool(convert_document, data, file.filename or "upload", backend)
    if conversation_id:
        store = get_store()
        cid = store.ensure_conversation(conversation_id)
        result.document_id = await run_in_threadpool(store.add_document, cid, result.filename, result.markdown)
        result.conversation_id = cid
    return result
