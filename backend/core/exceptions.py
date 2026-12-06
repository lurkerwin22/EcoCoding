"""Domain exceptions mapped to HTTP responses in main.py."""
from __future__ import annotations


class MindShiftError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ValidationFailed(MindShiftError):
    status_code = 422
    code = "validation_failed"


class UnsupportedFileType(MindShiftError):
    status_code = 415
    code = "unsupported_file_type"


class FileTooLarge(MindShiftError):
    status_code = 413
    code = "file_too_large"


class ConversionFailed(MindShiftError):
    status_code = 422
    code = "conversion_failed"


class DatasetUnavailable(MindShiftError):
    status_code = 503
    code = "dataset_unavailable"


class NoEligibleModel(MindShiftError):
    status_code = 409
    code = "no_eligible_model"


class LLMUnavailable(MindShiftError):
    status_code = 503
    code = "llm_unavailable"


class MemoryUpdateFailed(MindShiftError):
    status_code = 500
    code = "memory_update_failed"


class UnsafePath(MindShiftError):
    status_code = 400
    code = "unsafe_path"
