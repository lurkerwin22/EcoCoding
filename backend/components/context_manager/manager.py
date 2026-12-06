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
                      context_window: int | None = None, token_model: str | None = None) -> OptimizedContext:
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
                     summary_text=summary_text, summary_tokens=summary_tokens)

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
        context_md = "\n\n".join(parts)

        user_content = (f"{context_md}\n\n## Current request\n{current_request}" if context_md else current_request)
        llm_messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + \
                       [{"role": "user", "content": user_content}]

        opt = count_tokens(system_prompt + "\n" + user_content, token_model)
        baseline_text = system_prompt + "\n" + "\n".join(m["content"] for m in messages) + "\n" + \
            "\n".join(d["markdown"] for d in documents) + "\n" + current_request
        base = count_tokens(baseline_text, token_model)

        strategy = "optimized"
        if base.tokens <= opt.tokens and base.tokens <= hard_limit:
            # Short conversations: the structure costs more than it saves, so send
            # the raw history unchanged (nothing to optimise yet).
            strategy = "passthrough"
            llm_messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + \
                [{"role": m["role"], "content": m["content"]} for m in messages] + \
                ([{"role": "user", "content": "\n\n".join(d["markdown"] for d in documents)}] if documents else []) + \
                [{"role": "user", "content": current_request}]
            user_content = "\n".join(m["content"] for m in llm_messages)
            opt = base
        validation = validate_context(items, sel if strategy == "optimized" else _all_selected(items), user_content,
                                      current_request, opt.tokens, hard_limit)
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
            excluded=sel.excluded, validation=validation,
        )
