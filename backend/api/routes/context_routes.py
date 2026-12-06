from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool

from backend.api.dependencies import get_context_manager, get_store
from backend.components.context_manager.manager import OptimizedContext
from backend.schemas.requests import ContextBuildRequest, MessageIn

router = APIRouter(prefix="/context", tags=["Context Manager"])


@router.post("/conversations")
async def create_conversation(title: str | None = None) -> dict:
    return {"conversation_id": get_store().create_conversation(title)}


@router.get("/conversations")
async def list_conversations() -> list[dict]:
    return get_store().list_conversations()


@router.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str) -> dict:
    store = get_store()
    msgs = store.messages(conversation_id)
    docs = store.documents(conversation_id)
    if not msgs and not docs and conversation_id not in {c["id"] for c in store.list_conversations()}:
        raise HTTPException(404, "Conversation not found")
    return {"conversation_id": conversation_id, "messages": msgs,
            "documents": [{k: d[k] for k in ("id", "filename", "tokens", "created_at")} for d in docs],
            "summary": store.get_summary(conversation_id)}


@router.post("/conversations/{conversation_id}/messages")
async def add_message(conversation_id: str, msg: MessageIn) -> dict:
    store = get_store()
    cid = store.ensure_conversation(conversation_id)
    return {"message_id": store.add_message(cid, msg.role, msg.content)}


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str) -> dict:
    get_store().delete_conversation(conversation_id)
    return {"deleted": conversation_id}


@router.post("/build", response_model=OptimizedContext)
async def build_context(req: ContextBuildRequest) -> OptimizedContext:
    """Return the optimised context (pinned instructions, summary, relevant excerpts, recent turns) under budget."""
    return await run_in_threadpool(get_context_manager().build_context, req.conversation_id, req.current_request,
                                   req.system_prompt)
