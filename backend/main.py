"""MindShift 3.0 backend - FastAPI application.

Run:  uvicorn backend.main:app --reload     (from the repository root)
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.api.routes import (
    analytics_routes, context_routes, document_routes, pipeline_routes, prompt_routes, router_routes,
)
from backend.core.config import get_settings
from backend.core.exceptions import MindShiftError
from backend.core.logging import get_logger, setup_logging
from backend.monitoring.metrics import setup_tracing

settings = get_settings()
setup_logging(settings.log_level)
log = get_logger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    tracing = setup_tracing()
    log.info("Starting %s (helper_llm=%s, execution=%s, tracing=%s, dataset=%s)", settings.app_name,
             settings.helper_llm_enabled, settings.enable_execution, tracing, settings.dataset_path.exists())
    yield


app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan,
              description="Prompt Reorganizer, Document Converter, Context Manager and LLM Router "
                          "for sustainable LLM usage (MindShift 3.0).")
app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_credentials=False,
                   allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"])


@app.exception_handler(MindShiftError)
async def mindshift_error(_: Request, exc: MindShiftError):
    return JSONResponse(status_code=exc.status_code,
                        content={"error": {"code": exc.code, "message": exc.message, "details": exc.details}})


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"error": {"code": "invalid_request", "message": "Invalid request.",
                                                            "details": exc.errors()}})


@app.exception_handler(Exception)
async def unhandled(_: Request, exc: Exception):
    log.exception("Unhandled error: %s", type(exc).__name__)
    return JSONResponse(status_code=500, content={"error": {"code": "internal_error", "message": "Internal server error."}})


@app.get("/health", tags=["Health"])
async def health() -> dict:
    return {"status": "ok", "dataset_available": settings.dataset_path.exists(),
            "helper_llm": settings.helper_model or None, "execution_enabled": settings.enable_execution}


for r in (prompt_routes, document_routes, context_routes, router_routes, pipeline_routes, analytics_routes):
    app.include_router(r.router, prefix=settings.api_prefix)

# Serve the Tally frontend from the same origin (http://localhost:8000/), so no CORS setup is needed.
# Mounted last so API routes, /health and /docs take precedence.
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
