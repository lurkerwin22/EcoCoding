import threading

from backend.components.context_manager.analyzer import analyze, chunk_markdown, collect
from backend.components.context_manager.manager import ContextManager
from backend.components.context_manager.store import ConversationStore

CONVO = [
    ("user", "We decided to use brushless motors for the drone."),
    ("assistant", "Great. I suggest a 4S battery with 1500mAh capacity. Brushless motors are efficient."),
    ("user", "Always answer in metric units."),
    ("user", "What frame size works best?"),
    ("assistant", "A 250mm frame is common for this class."),
    ("user", "We decided to use brushless motors for the drone."),
    ("user", "We are changing it to coreless motors instead of brushless motors."),
    ("assistant", "Coreless motors suit micro drones under 100g."),
]


def _store(tmp_path, convo=CONVO):
    st = ConversationStore(tmp_path / "c.db")
    cid = st.create_conversation()
    for role, text in convo:
        st.add_message(cid, role, text)
    return st, cid


def test_duplicates_and_superseded_decisions(tmp_path):
    st, cid = _store(tmp_path)
    items = collect(st.messages(cid), [])
    analyze(items, "battery life with coreless motors")
    by_text = {i.id: i for i in items}
    assert by_text["m6"].redundant_of == "m1"
    assert by_text["m1"].superseded_by == "m7"
    assert by_text["m2"].importance == "normal"  # assistant suggestion is never pinned


def test_build_context_keeps_instructions_and_drops_outdated(tmp_path, monkeypatch):
    monkeypatch.setenv("CONTEXT_KEEP_RECENT_TURNS", "1")
    from backend.core.config import get_settings
    get_settings.cache_clear()
    long_convo = CONVO + [("user", "Tell me about propeller pitch. " * 20), ("assistant", "Pitch is the distance... " * 40)] * 3 \
        + [("user", "OK.")]
    st, cid = _store(tmp_path, long_convo)
    st.add_document(cid, "spec.md", "# Weight\nTotal weight must stay under 95 g.\n\n# Colors\nThe frame is red and blue.")
    ctx = ContextManager(st).build_context(cid, "How long will the battery last with coreless motors given the weight limit?")
    text = ctx.messages[-1]["content"]
    assert ctx.strategy == "optimized"
    assert "Always answer in metric units." in text
    assert "coreless motors instead of brushless" in text
    assert "We decided to use brushless motors" not in text.split("## Earlier")[0]
    assert "95 g" in text
    assert ctx.optimized_tokens < ctx.baseline_tokens
    assert ctx.validation.passed
    reasons = {e["reason"].split(":")[0] for e in ctx.excluded}
    assert {"duplicate_of", "superseded_by"} <= reasons


def test_budget_respected(tmp_path, monkeypatch):
    monkeypatch.setenv("CONTEXT_INPUT_BUDGET", "300")
    monkeypatch.setenv("CONTEXT_OUTPUT_RESERVE", "50")
    from backend.core.config import get_settings
    get_settings.cache_clear()
    convo = [("user", f"Fact number {i}: the sensor reading was {i * 3} units on day {i}.") for i in range(60)]
    st, cid = _store(tmp_path, convo)
    ctx = ContextManager(st).build_context(cid, "Summarise sensor readings")
    assert ctx.optimized_tokens <= ctx.budget["hard_input_limit"]
    assert any(e["reason"] in {"over_budget", "summarised"} for e in ctx.excluded)


def test_short_conversation_passthrough(tmp_path):
    st, cid = _store(tmp_path, [("user", "Hi"), ("assistant", "Hello!")])
    ctx = ContextManager(st).build_context(cid, "What is 2+2?")
    assert ctx.strategy == "passthrough"
    assert ctx.optimized_tokens == ctx.baseline_tokens


def test_chunking():
    md = "# A\n" + ("word " * 600) + "\n\n# B\nshort"
    chunks = chunk_markdown(md, max_tokens=200)
    assert len(chunks) >= 3 and chunks[-1].startswith("# B")


def test_concurrent_writes(tmp_path):
    st = ConversationStore(tmp_path / "c.db")
    cid = st.create_conversation()
    threads = [threading.Thread(target=lambda i=i: st.add_message(cid, "user", f"msg {i}")) for i in range(25)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(st.messages(cid)) == 25


def test_summary_cached_and_extractive(tmp_path, monkeypatch):
    monkeypatch.setenv("CONTEXT_KEEP_RECENT_TURNS", "1")
    from backend.core.config import get_settings
    get_settings.cache_clear()
    st, cid = _store(tmp_path, [("user", f"Question {i} about topic {i}?") for i in range(10)])
    cm = ContextManager(st)
    cm.build_context(cid, "next")
    s1 = st.get_summary(cid)
    assert s1 and s1["method"] == "extractive"
    cm.build_context(cid, "next again")
    assert st.get_summary(cid)["updated_at"] == s1["updated_at"]  # no re-summarisation without new turns


def test_long_message_pins_only_instruction_lines(tmp_path):
    long_msg = ("## Objective\nBuild a REST API for a todo app with tasks, users, tags and comments.\n\n## Constraints\n"
                "- Don't use any ORM.\n- Each task title is at most 120 characters.\n\n## Context\n"
                + "The team has used this stack for several internal tools over the past two years. " * 6)
    st, cid = _store(tmp_path, [("user", long_msg)])
    items = collect(st.messages(cid), [])
    analyze(items, "next step")
    pinned = [i for i in items if i.pinned]
    assert pinned and all(i.kind == "extract" for i in pinned)
    assert any("Don't use any ORM." == i.text for i in pinned)
    assert not any(i.kind == "message" and i.pinned for i in items)


def test_attached_document_sent_whole_even_if_irrelevant_and_over_history_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("CONTEXT_INPUT_BUDGET", "300")
    from backend.core.config import get_settings
    get_settings.cache_clear()
    long_convo = CONVO + [("user", "Tell me about propeller pitch. " * 20), ("assistant", "Pitch is the distance... " * 40)] * 3
    st, cid = _store(tmp_path, long_convo)
    old = st.add_document(cid, "old.md", "# Old notes\nUnrelated gardening tips about tomatoes.")
    body = "\n\n".join(f"## Section {k}\nInvoice line {k}: 12 units of part X-{k} at 3.50 EUR." for k in range(60))
    new = st.add_document(cid, "invoice.md", "# Invoice 2026-118\n\n" + body)
    ctx = ContextManager(st).build_context(cid, "Summarise this.", attached_document_ids=[new])
    get_settings.cache_clear()
    user = ctx.messages[-1]["content"]
    assert "## Attached documents (sent with this request)" in user and "### invoice.md" in user
    assert "Invoice line 59: 12 units of part X-59" in user  # whole document, beyond the 300-token history budget
    assert user.index("## Attached documents") < user.index("## Current request\nSummarise this.")
    assert "tomatoes" not in user.split("## Current request")[0].split("## Attached documents")[1]
    rep = ctx.attached_documents
    assert rep == [{"document_id": new, "filename": "invoice.md", "chunks_total": rep[0]["chunks_total"],
                    "chunks_included": rep[0]["chunks_total"], "tokens_included": rep[0]["tokens_included"], "complete": True}]
    assert ctx.validation.checks["attached_documents_sent"] and old != new


def test_attached_document_in_short_conversation_goes_with_the_prompt(tmp_path):
    st, cid = _store(tmp_path, [("user", "Hi")])
    doc = st.add_document(cid, "a.md", "# Title\nThe launch date is 3 March.")
    ctx = ContextManager(st).build_context(cid, "When is the launch?", attached_document_ids=[doc])
    last = ctx.messages[-1]["content"]
    assert "The launch date is 3 March." in last and last.rstrip().endswith("When is the launch?")
    assert ctx.attached_documents[0]["complete"] is True
