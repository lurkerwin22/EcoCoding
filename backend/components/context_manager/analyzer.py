"""Steps 1-2: collect context items and analyse relevance, importance and redundancy.

Relevance uses an embedding model through LiteLLM when EMBEDDING_MODEL is set,
otherwise an offline bag-of-words cosine similarity (labelled in the output).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from backend.core.config import get_settings
from backend.core.logging import get_logger
from backend.utils.text_utils import cosine_tf, keywords
from backend.utils.token_counter import count_tokens

log = get_logger("context.analyzer")

INSTRUCTION_RE = re.compile(r"\b(always|never|from now on|remember (that|to)|make sure|don't|do not|must|should not|i prefer|please use|keep it|respond in|answer in)\b", re.I)
DECISION_RE = re.compile(r"\b(we (decided|chose|agreed|will use|are going with|go with)|let'?s (use|go with)|decision|i('ll| will) use|switch(ing)? to|chang(e|ing) (it |the \w+ )?to|instead of|final(ly)? (choice|answer))\b", re.I)
FACT_RE = re.compile(r"\b(my name is|i am|i'm a|deadline|budget|due (on|by)|version \d|our (team|company|project)|the project is)\b", re.I)
CHANGE_RE = re.compile(r"\b(switch(ing)? to|chang(e|ing)|instead( of)?|no longer|not anymore|replace|update(d)? (the )?decision)\b", re.I)


@dataclass
class ContextItem:
    id: str
    kind: str  # message | document_chunk
    role: str  # user | assistant | document
    text: str
    tokens: int
    position: int  # chronological index (0 = oldest)
    importance: str = "normal"  # instruction | decision | fact | normal
    relevance: float = 0.0
    redundant_of: str | None = None
    superseded_by: str | None = None
    meta: dict = field(default_factory=dict)

    @property
    def pinned(self) -> bool:
        return self.importance in {"instruction", "decision", "fact"} and self.role == "user" \
            and self.redundant_of is None and self.superseded_by is None


def chunk_markdown(markdown: str, max_tokens: int = 400) -> list[str]:
    """Split a document by headings, then by paragraphs, into chunks of <= max_tokens."""
    sections = re.split(r"(?m)^(?=#{1,6} )", markdown)
    chunks: list[str] = []
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        if count_tokens(sec).tokens <= max_tokens:
            chunks.append(sec)
            continue
        buf = ""
        paras: list[str] = []
        for para in sec.split("\n\n"):
            if count_tokens(para).tokens <= max_tokens:
                paras.append(para)
                continue
            words, piece = para.split(" "), []  # oversized paragraph: split on words
            for w in words:
                piece.append(w)
                if count_tokens(" ".join(piece)).tokens >= max_tokens:
                    paras.append(" ".join(piece))
                    piece = []
            if piece:
                paras.append(" ".join(piece))
        for para in paras:
            candidate = f"{buf}\n\n{para}".strip()
            if buf and count_tokens(candidate).tokens > max_tokens:
                chunks.append(buf)
                buf = para
            else:
                buf = candidate
        if buf:
            chunks.append(buf)
    return chunks


LONG_MESSAGE_TOKENS = 80


def _candidate_lines(text: str) -> list[str]:
    out = []
    for line in text.split("\n"):
        line = re.sub(r"^\s*(?:[-*]|\d+[.)])\s+", "", line).strip()
        if line and not line.startswith("#") and not line.startswith("```"):
            out.extend(s for s in re.split(r"(?<=[.!?])\s+", line) if s)
    return out


def classify_importance(text: str, role: str) -> str:
    if role != "user":
        return "normal"  # assistant suggestions are never pinned as user decisions
    if DECISION_RE.search(text):
        return "decision"
    if INSTRUCTION_RE.search(text):
        return "instruction"
    if FACT_RE.search(text):
        return "fact"
    return "normal"


def _embed(texts: list[str]) -> list[list[float]] | None:
    model = get_settings().embedding_model
    if not model:
        return None
    try:
        import litellm

        resp = litellm.embedding(model=model, input=texts, timeout=get_settings().llm_timeout_s)
        return [d["embedding"] for d in resp.data]
    except Exception as exc:
        log.warning("Embedding failed, using lexical similarity: %s", type(exc).__name__)
        return None


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def collect(messages: list[dict], documents: list[dict], summary_upto: int = 0) -> list[ContextItem]:
    items: list[ContextItem] = []
    pos = 0
    for m in messages:
        items.append(ContextItem(id=f"m{m['id']}", kind="message", role=m["role"], text=m["content"],
                                 tokens=m["tokens"], position=pos, meta={"message_id": m["id"],
                                                                         "summarised": m["id"] <= summary_upto}))
        pos += 1
    for d in documents:
        for i, chunk in enumerate(chunk_markdown(d["markdown"])):
            items.append(ContextItem(id=f"d{d['id']}.{i}", kind="document_chunk", role="document", text=chunk,
                                     tokens=count_tokens(chunk).tokens, position=pos,
                                     meta={"filename": d["filename"], "doc_id": d["id"], "chunk": i}))
        pos += 1
    return items


def analyze(items: list[ContextItem], query: str) -> str:
    """Annotate items in place. Returns the similarity method used."""
    vectors = _embed([query] + [i.text for i in items]) if items else None
    method = "embedding" if vectors else "lexical_cosine"
    n = max(1, len(items))
    extracts: list[ContextItem] = []
    for idx, it in enumerate(items):
        it.importance = classify_importance(it.text, it.role)
        if it.importance != "normal" and it.kind == "message" and it.tokens > LONG_MESSAGE_TOKENS:
            # Long messages are not pinned whole: only their instruction/decision/fact lines are.
            it.importance = "normal"
            for k, line in enumerate(_candidate_lines(it.text)):
                imp = classify_importance(line, it.role)
                if imp != "normal":
                    extracts.append(ContextItem(id=f"{it.id}.x{k}", kind="extract", role=it.role, text=line,
                                                tokens=count_tokens(line).tokens, position=it.position,
                                                importance=imp, meta={"from": it.id}))
        sim = _cos(vectors[0], vectors[idx + 1]) if vectors else cosine_tf(query, it.text)
        recency = it.position / n  # 0 (oldest) .. 1 (newest)
        it.relevance = round(0.8 * sim + 0.2 * recency * (1 if it.kind == "message" else 0), 4)

    for ex in extracts:
        ex.relevance = cosine_tf(query, ex.text)
    items.extend(extracts)

    # Redundancy: near-duplicate of an earlier item.
    for i, it in enumerate(items):
        for prev in items[:i]:
            if prev.redundant_of is None and prev.kind == it.kind and cosine_tf(prev.text, it.text) >= 0.92:
                it.redundant_of = prev.id
                break

    # Outdated decisions: a later user decision that announces a change and talks about the same subject.
    decisions = [i for i in items if i.importance in {"decision", "instruction"} and i.role == "user"
                 and i.redundant_of is None]
    for i, newer in enumerate(decisions):
        if not CHANGE_RE.search(newer.text):
            continue
        new_kw = set(keywords(newer.text))
        for older in decisions[:i]:
            overlap = len(new_kw & set(keywords(older.text))) / max(1, min(len(new_kw), len(set(keywords(older.text)))))
            if older.superseded_by is None and overlap >= 0.3:
                older.superseded_by = newer.id
    return method
