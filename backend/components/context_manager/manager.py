"""Context Manager orchestrator: collect -> analyse -> optimise -> select -> validate."""
from __future__ import annotations

from pydantic import BaseModel

from backend.components.context_manager.analyzer import analyze, collect
from backend.components.context_manager.optimizer import summarize
from backend.components.context_manager.selector import select
from backend.components.context_manager.store import ConversationStore
from backend.components.context_manager.validator import ContextValidation, validate_context
from backend.core.config import get_settings
from backend.utils.token_counter import count_tokens, reduction_pct

# Re-summarise only when this many new old-turn tokens accumulated (avoid an LLM call per message).
RESUMMARISE_AFTER_TOKENS = 400


class OptimizedContext(BaseModel):
    conversation_id: str
    strategy: str  # optimized | passthrough
    messages: list[dict]  # ready for an LLM call (system + user)
    context_markdown: str
    baseline_tokens: int  # full history + all documents + request
    optimized_tokens: int
    token_reduction_percentage: float
    token_count_method: str
    token_count_exact: bool
    budget: dict
    similarity_method: str
    summary_method: str
    included: dict
    attached_documents: list[dict] = []
    excluded: list[dict]
    validation: ContextValidation


def _all_selected(items):
    from backend.components.context_manager.selector import Selection
    return Selection(recent=[i for i in items if i.kind == "message"])


class ContextManager:
    def __init__(self, store: ConversationStore):
        self.store = store

    def _maybe_refresh_summary(self, cid: str, items, keep_ids: set[str]) -> tuple[str, int, str]:
        older = [i for i in items if i.kind == "message" and i.id not in keep_ids
                 and not i.pinned and i.redundant_of is None and i.superseded_by is None]
        if not older:
            return "", 0, "none"
        existing = self.store.get_summary(cid)
        last_id = older[-1].meta["message_id"]
        if existing and existing["upto_message_id"] >= last_id:
            return existing["text"], existing["tokens"], existing["method"]
        new_tokens = sum(i.tokens for i in older if not existing or i.meta["message_id"] > existing["upto_message_id"])
        if existing and new_tokens < RESUMMARISE_AFTER_TOKENS:
            # cheap path: append extractive lines for the few new turns
            from backend.components.context_manager.optimizer import extractive_summary
            extra = extractive_summary([i for i in older if i.meta["message_id"] > existing["upto_message_id"]])
            text = (existing["text"] + "\n" + extra).strip()
            method = existing["method"] + "+extractive"
        else:
            text, method = summarize(older)
        self.store.save_summary(cid, last_id, text, method)
        return text, count_tokens(text).tokens, method

    def build_context(self, conversation_id: str, current_request: str, system_prompt: str = "",
                      context_window: int | None = None, token_model: str | None = None,
                      attached_document_ids: list[int] | None = None) -> OptimizedContext:
        attached_ids = set(attached_document_ids or [])
        s = get_settings()
        window = context_window or s.context_window
        messages = self.store.messages(conversation_id)
        documents = self.store.documents(conversation_id)
        items = collect(messages, documents)
        similarity = analyze(items, current_request)

        sys_tokens = count_tokens(system_prompt, token_model).tokens if system_prompt else 0
        req_tokens = count_tokens(current_request, token_model).tokens
        hard_limit = min(s.input_budget, window - s.output_reserve)
        available = max(0, hard_limit - sys_tokens - req_tokens - 60)  # 60 = section headers/message overhead

        msg_items = [i for i in items if i.kind == "message"]
        keep_ids = {m.id for m in msg_items[-s.keep_recent_turns * 2:]} if s.keep_recent_turns else set()
        summary_text, summary_tokens, summary_method = self._maybe_refresh_summary(conversation_id, items, keep_ids)

        sel = select(items, available=available, keep_recent_turns=s.keep_recent_turns,
                     summary_text=summary_text, summary_tokens=summary_tokens, attached_doc_ids=attached_ids,
                     attached_available=max(0, window - s.output_reserve - sys_tokens - req_tokens - 60))

        parts: list[str] = []
        if sel.pinned:
            parts.append("## Standing instructions and decisions (from the user)\n" +
                         "\n".join(f"- {i.text}" for i in sel.pinned))
        if sel.summary:
            parts.append("## Earlier conversation (summary)\n" + sel.summary)
        if sel.documents:
            parts.append("## Relevant document excerpts\n" + "\n\n".join(
                f"[{i.meta.get('filename', 'document')}]\n{i.text}" for i in sel.documents))
        if sel.recent:
            parts.append("## Recent conversation\n" + "\n".join(f"{i.role.upper()}: {i.text}" for i in sel.recent))
        if sel.attached:
            by_doc: dict[int, list] = {}
            for it in sel.attached:
                by_doc.setdefault(it.meta["doc_id"], []).append(it)
            parts.append("## Attached documents (sent with this request)\n" + "\n\n".join(
                f"### {chunks[0].meta.get('filename', 'document')}\n" + "\n\n".join(c.text for c in chunks)
                for chunks in by_doc.values()))
        context_md = "\n\n".join(parts)
        attached_report = []
        for d in documents:
            if d["id"] in attached_ids:
                total = [i for i in items if i.kind == "document_chunk" and i.meta.get("doc_id") == d["id"]]
                inc = [i for i in sel.attached if i.meta.get("doc_id") == d["id"]]
                attached_report.append({"document_id": d["id"], "filename": d["filename"], "chunks_total": len(total),
                                        "chunks_included": len(inc), "tokens_included": sum(i.tokens for i in inc),
                                        "complete": len(inc) == len(total)})

        user_content = (f"{context_md}\n\n## Current request\n{current_request}" if context_md else current_request)
        llm_messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + \
                       [{"role": "user", "content": user_content}]

        opt = count_tokens(system_prompt + "\n" + user_content, token_model)
        baseline_text = system_prompt + "\n" + "\n".join(m["content"] for m in messages) + "\n" + \
            "\n".join(d["markdown"] for d in documents) + "\n" + current_request
        base = count_tokens(baseline_text, token_model)

        # Documents the user attached to this request may use the model's full window (see selector).
        effective_limit = max(hard_limit, window - s.output_reserve) if attached_ids else hard_limit
        strategy = "optimized"
        if base.tokens <= opt.tokens and base.tokens <= effective_limit:
            # Short conversations: the structure costs more than it saves, so send
            # the raw history unchanged (nothing to optimise yet).
            strategy = "passthrough"
            attached_docs = [d for d in documents if d["id"] in attached_ids]
            earlier_docs = [d for d in documents if d["id"] not in attached_ids]
            llm_messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + \
                [{"role": m["role"], "content": m["content"]} for m in messages] + \
                ([{"role": "user", "content": "\n\n".join(d["markdown"] for d in earlier_docs)}] if earlier_docs else []) + \
                [{"role": "user", "content": (
                    "## Attached documents (sent with this request)\n" + "\n\n".join(
                        f"### {d['filename']}\n{d['markdown']}" for d in attached_docs) +
                    f"\n\n## Current request\n{current_request}") if attached_docs else current_request}]
            user_content = "\n".join(m["content"] for m in llm_messages)
            opt = base
            for r in attached_report:  # passthrough sends every document whole
                r.update(chunks_included=r["chunks_total"], complete=True,
                         tokens_included=next(d["tokens"] for d in documents if d["id"] == r["document_id"]))
        validation = validate_context(items, sel if strategy == "optimized" else _all_selected(items), user_content,
                                      current_request, opt.tokens, effective_limit)
        return OptimizedContext(
            conversation_id=conversation_id, strategy=strategy, messages=llm_messages, context_markdown=context_md,
            baseline_tokens=base.tokens, optimized_tokens=opt.tokens,
            token_reduction_percentage=reduction_pct(base.tokens, opt.tokens),
            token_count_method=opt.method, token_count_exact=opt.exact,
            budget={"context_window": window, "input_budget": s.input_budget, "output_reserve": s.output_reserve,
                    "hard_input_limit": hard_limit, "available_for_context": available,
                    "used_for_context": sel.used_tokens, "system_tokens": sys_tokens, "request_tokens": req_tokens},
            similarity_method=similarity, summary_method=summary_method,
            included={"pinned": [i.id for i in sel.pinned], "recent": [i.id for i in sel.recent],
                      "documents": [i.id for i in sel.documents], "summary_tokens": sel.summary_tokens},
            attached_documents=attached_report, excluded=sel.excluded, validation=validation,
        )
