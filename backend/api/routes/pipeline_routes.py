from fastapi import APIRouter
from starlette.concurrency import run_in_threadpool

from backend.api.dependencies import get_pipeline
from backend.schemas.requests import PipelineRequest

router = APIRouter(prefix="/optimization", tags=["Full pipeline"])


@router.post("/run")
async def run(req: PipelineRequest) -> dict:
    """Prompt Reorganizer -> Context Manager -> LLM Router (-> execute/evaluate/escalate) -> monitoring."""
    return await run_in_threadpool(
        get_pipeline().run, req.prompt, conversation_id=req.conversation_id, output_length=req.output_length,
        include_context=req.include_context, execute=req.execute,
        priorities=req.priorities.model_dump() if req.priorities else None, baseline_model=req.baseline_model,
        attached_document_ids=req.attached_document_ids)
