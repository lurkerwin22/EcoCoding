"""Step 5: context validation - important information retained, budget respected."""
from __future__ import annotations

from pydantic import BaseModel

from backend.components.context_manager.analyzer import ContextItem
from backend.components.context_manager.selector import Selection


class ContextValidation(BaseModel):
    passed: bool
    checks: dict[str, bool]
    lost_important_items: list[str] = []
    notes: list[str] = []


def validate_context(items: list[ContextItem], sel: Selection, final_text: str, current_request: str,
                     total_tokens: int, hard_limit: int) -> ContextValidation:
    important = [i for i in items if i.pinned]
    lost = [i.id for i in important if i.text not in final_text]
    checks = {
        "current_request_included": current_request.strip() in final_text,
        "pinned_instructions_retained": not lost,
        "within_budget": total_tokens <= hard_limit,
        "no_superseded_items_pinned": all(i.superseded_by is None for i in sel.pinned),
    }
    notes = []
    missing_attached = [i.id for i in items if i.kind == "document_chunk" and i in sel.attached and i.text not in final_text]
    checks["attached_documents_sent"] = not missing_attached
    if lost:
        notes.append("Some pinned user instructions/decisions did not fit the budget; raise CONTEXT_INPUT_BUDGET.")
    return ContextValidation(passed=all(checks.values()), checks=checks, lost_important_items=lost, notes=notes)
