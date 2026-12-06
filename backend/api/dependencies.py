"""Shared singletons for the API layer."""
from __future__ import annotations

from functools import lru_cache

from backend.components.context_manager.manager import ContextManager
from backend.components.context_manager.store import ConversationStore
from backend.core.config import get_settings
from backend.monitoring.metrics import Metrics
from backend.services.pipeline_service import PipelineService


@lru_cache
def get_store() -> ConversationStore:
    return ConversationStore(get_settings().db_path)


@lru_cache
def get_metrics() -> Metrics:
    return Metrics(get_settings().db_path)


@lru_cache
def get_context_manager() -> ContextManager:
    return ContextManager(get_store())


@lru_cache
def get_pipeline() -> PipelineService:
    return PipelineService(get_store(), get_metrics())


def reset_dependencies() -> None:
    for fn in (get_store, get_metrics, get_context_manager, get_pipeline):
        fn.cache_clear()
