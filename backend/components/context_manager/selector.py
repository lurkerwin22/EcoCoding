"""Step 4: context selection under a token budget.

Budget terms (kept distinct on purpose):
* context_window  - what the target model can hold in total.
* input_budget    - what this application allows for input (config).
* output_reserve  - tokens kept free for the answer.
available_for_context = min(input_budget, context_window - output_reserve)
                        - system tokens - current request tokens

Priority: pinned user instructions/decisions/facts > recent turns > relevant
document chunks > summary of older turns. Redundant and superseded items are
excluded with a reason.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from backend.components.context_manager.analyzer import ContextItem

MIN_DOC_RELEVANCE = 0.05


@dataclass
class Selection:
    pinned: list[ContextItem] = field(default_factory=list)
    recent: list[ContextItem] = field(default_factory=list)
    documents: list[ContextItem] = field(default_factory=list)
    attached: list[ContextItem] = field(default_factory=list)  # documents sent with THIS request
    summary: str = ""
    summary_tokens: int = 0
    excluded: list[dict] = field(default_factory=list)
    available_tokens: int = 0
    used_tokens: int = 0


def select(items: list[ContextItem], *, available: int, keep_recent_turns: int,
           summary_text: str, summary_tokens: int, attached_doc_ids: set[int] | None = None,
           attached_available: int | None = None) -> Selection:
    sel = Selection(available_tokens=available)
    used = 0

    def take(it: ContextItem, bucket: list, limit: int | None = None) -> bool:
        nonlocal used
        if used + it.tokens > (available if limit is None else limit):
            sel.excluded.append({"id": it.id, "reason": "over_budget", "tokens": it.tokens})
            return False
        bucket.append(it)
        used += it.tokens
        return True

    messages = [i for i in items if i.kind == "message"]
    docs = [i for i in items if i.kind == "document_chunk"]
    recent_ids = {m.id for m in messages[-keep_recent_turns * 2:]} if keep_recent_turns > 0 else set()
    chosen: set[str] = set()

    for it in items:
        if it.redundant_of:
            sel.excluded.append({"id": it.id, "reason": f"duplicate_of:{it.redundant_of}", "tokens": it.tokens})
            chosen.add(it.id)
        elif it.superseded_by:
            sel.excluded.append({"id": it.id, "reason": f"superseded_by:{it.superseded_by}", "tokens": it.tokens})
            chosen.add(it.id)

    # 1. pinned user content (verbatim, never summarised away), incl. lines extracted from long messages
    for it in [i for i in items if i.kind in ("message", "extract")]:
        if it.id not in chosen and it.pinned:
            take(it, sel.pinned)
            chosen.add(it.id)
    # 1b. documents the user attached to THIS request travel with it (document order). The user asked for
    #     them explicitly, so they may use the model's whole context window (attached_available), not just
    #     the application's history budget; history then only gets whatever is left.
    attached_doc_ids = attached_doc_ids or set()
    for it in docs:
        if it.meta.get("doc_id") in attached_doc_ids and it.id not in chosen:
            take(it, sel.attached, max(available, attached_available or 0))
            chosen.add(it.id)
    # 2. recent turns, newest first, then restored to chronological order
    for it in reversed(messages):
        if it.id in recent_ids and it.id not in chosen:
            take(it, sel.recent)
            chosen.add(it.id)
    sel.recent.sort(key=lambda i: i.position)
    # 3. relevant document chunks, most relevant first
    for it in sorted(docs, key=lambda i: -i.relevance):
        if it.id in chosen:
            continue
        if it.relevance < MIN_DOC_RELEVANCE:
            sel.excluded.append({"id": it.id, "reason": "not_relevant", "tokens": it.tokens})
        else:
            take(it, sel.documents)
        chosen.add(it.id)
    sel.documents.sort(key=lambda i: i.position)
    # 4. summary of older turns
    older = [m for m in messages if m.id not in chosen]
    if older:
        if summary_text and used + summary_tokens <= available:
            sel.summary, sel.summary_tokens = summary_text, summary_tokens
            used += summary_tokens
            sel.excluded += [{"id": m.id, "reason": "summarised", "tokens": m.tokens} for m in older]
        else:
            sel.excluded += [{"id": m.id, "reason": "over_budget", "tokens": m.tokens} for m in older]
    sel.used_tokens = used
    return sel
