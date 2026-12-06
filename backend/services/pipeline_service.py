"""Global orchestrator: Prompt Reorganizer -> Context Manager -> LLM Router -> Monitoring.

Each component keeps its own contract; this service only wires them together.
"""
from __future__ import annotations

import time

from backend.components.context_manager.manager import ContextManager
from backend.components.context_manager.store import ConversationStore
from backend.components.llm_router.router import helper_call_impact, route
from backend.components.prompt_reorganizer.pipeline import reorganize
from backend.core.config import get_settings
from backend.monitoring.metrics import Metrics
from backend.utils.token_counter import reduction_pct

SYSTEM_PROMPT = "You are a helpful assistant. Follow the user's standing instructions and decisions."


class PipelineService:
    def __init__(self, store: ConversationStore, metrics: Metrics):
        self.store = store
        self.context = ContextManager(store)
        self.metrics = metrics

    def run(self, prompt: str, *, conversation_id: str | None = None, output_length: str | None = None,
            include_context: bool = True, execute: bool = False, priorities: dict | None = None,
            baseline_model: str | None = None, save_to_history: bool = True,
            attached_document_ids: list[int] | None = None) -> dict:
        t0 = time.perf_counter()
        s = get_settings()

        # 1. Prompt Reorganizer
        reorg = reorganize(prompt)
        optimized_prompt = reorg.optimized_prompt

        # 2. Context Manager
        cid = self.store.ensure_conversation(conversation_id)
        ctx = None
        if include_context:
            ctx = self.context.build_context(cid, optimized_prompt, system_prompt=SYSTEM_PROMPT,
                                             attached_document_ids=attached_document_ids)
            messages = ctx.messages
        else:
            user = optimized_prompt
            if attached_document_ids:  # documents still travel with the prompt even without conversation context
                docs = [d for d in self.store.documents(cid) if d["id"] in set(attached_document_ids)]
                user = "## Attached documents\n" + "\n\n".join(f"### {d['filename']}\n{d['markdown']}" for d in docs) + \
                    f"\n\n## Current request\n{optimized_prompt}"
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]

        # 3. LLM Router (select, optionally execute + evaluate + escalate)
        result = route(optimized_prompt, messages=messages, output_length=output_length, execute=execute,
                       priorities=priorities, baseline_model=baseline_model)

        # 4. Persist conversation (optimized prompt is stored, so future context is smaller too)
        if save_to_history:
            self.store.add_message(cid, "user", optimized_prompt)
            if result.final_answer:
                self.store.add_message(cid, "assistant", result.final_answer,
                                       model=(result.final_model or {}).get("model"))

        # 5. Monitoring: token statistics and pipeline overhead
        helper_calls = (1 if reorg.extraction_method == "llm" else 0) + \
            (1 if ctx and ctx.summary_method.startswith("llm") else 0) + \
            sum(1 for a in result.attempts if a.evaluation and "llm_judge" in a.evaluation.method)
        overhead = helper_call_impact(s.helper_model, helper_calls) if helper_calls else helper_call_impact("", 0)

        ctx_baseline = ctx.baseline_tokens - reorg.optimized_tokens + reorg.original_tokens if ctx else reorg.original_tokens
        ctx_optimized = ctx.optimized_tokens if ctx else reorg.optimized_tokens
        token_stats = {
            "prompt": {"original_tokens": reorg.original_tokens, "optimized_tokens": reorg.optimized_tokens,
                       "token_reduction_percentage": reorg.token_reduction_percentage},
            "total_input": {"baseline_tokens": ctx_baseline, "optimized_tokens": ctx_optimized,
                            "token_reduction_percentage": reduction_pct(ctx_baseline, ctx_optimized),
                            "baseline_definition": "original prompt + full conversation history + full documents"},
            "count_method": reorg.token_count_method, "exact": reorg.token_count_exact,
        }
        gen = result.impact["generation_total"]
        overhead_est = overhead.get("estimate") or {}
        total_pipeline = {k: (round(v + (overhead_est.get(k) or 0), 6) if v is not None else None) for k, v in gen.items()}

        sel = result.selection.selected_model
        best_eval = max((a.evaluation.score for a in result.attempts if a.evaluation), default=None)
        elapsed = round(time.perf_counter() - t0, 3)
        base = result.impact["baseline_model_per_query"]
        run_id = self.metrics.record("pipeline", prompt, {
            "conversation_id": cid,
            "original_tokens": reorg.original_tokens, "optimized_tokens": reorg.optimized_tokens,
            "token_reduction_pct": reorg.token_reduction_percentage,
            "context_baseline_tokens": ctx_baseline, "context_optimized_tokens": ctx_optimized,
            "output_length": result.selection.output_length, "selected_model": sel["model"],
            "baseline_model": result.selection.baseline_model["model"],
            "executed_model": (result.final_model or {}).get("model"), "execution_status": result.execution_status,
            "attempts": len(result.attempts), "quality_score": best_eval,
            "energy_wh": total_pipeline.get("energy_wh"), "carbon_g": total_pipeline.get("carbon_gco2e"),
            "water_ml": total_pipeline.get("water_total_ml"),
            "baseline_energy_wh": base.get("energy_wh"), "baseline_carbon_g": base.get("carbon_gco2e"),
            "baseline_water_ml": base.get("water_total_ml"), "latency_s": elapsed,
        })

        return {
            "run_id": run_id,
            "conversation_id": cid,
            "original_prompt": prompt,
            "optimized_prompt": optimized_prompt,
            "prompt_validation": reorg.validation.model_dump(),
            "prompt_validation_status": reorg.validation_status,
            "extraction_method": reorg.extraction_method,
            "token_statistics": token_stats,
            "context": None if not ctx else {
                "strategy": ctx.strategy, "budget": ctx.budget, "included": ctx.included, "excluded": ctx.excluded,
                "attached_documents": ctx.attached_documents,
                "similarity_method": ctx.similarity_method, "summary_method": ctx.summary_method,
                "validation": ctx.validation.model_dump()},
            "analysis": result.analysis.model_dump(),
            "categories": result.analysis.categories,
            "global_weights": result.selection.global_weights,
            "weighting_rules": result.selection.weighting_rules,
            "selected_model": {k: sel[k] for k in ("model", "api_id", "provider", "tier")},
            "selected_model_scores": {k: sel[k] for k in ("final_score", "quality_score", "performance_score",
                                                          "environment_score", "quality_coverage")},
            "baseline_model": {k: result.selection.baseline_model[k] for k in ("model", "api_id", "provider", "strategy")},
            "ranked_models": result.selection.ranked_models,
            "excluded_models": result.selection.excluded_models,
            "explanation": result.selection.explanation,
            "data_coverage": result.selection.data_coverage,
            "environmental_estimates": {
                **result.impact,
                "pipeline_overhead": overhead,
                "total_pipeline": total_pipeline,
                "total_pipeline_savings_vs_baseline": {
                    k: (round((base[k] - total_pipeline[k]) / base[k] * 100, 2)
                        if base.get(k) and total_pipeline.get(k) is not None else None) for k in base},
            },
            "model_input": messages,  # exactly what was (or would be) sent to the model
            "execution": {
                "status": result.execution_status, "note": result.execution_note,
                "final_model": result.final_model, "final_answer": result.final_answer,
                "attempts": [a.model_dump(exclude={"answer"}) for a in result.attempts],
            },
            "optimization_summary": {
                "prompt_token_reduction_pct": reorg.token_reduction_percentage,
                "input_token_reduction_pct": token_stats["total_input"]["token_reduction_percentage"],
                "selected_vs_baseline_energy_saving_pct": (result.impact["savings_vs_baseline"].get("energy_wh") or {}).get("saving_pct"),
                "note": "Token reduction and energy savings are reported separately: dataset energy figures depend "
                        "on output length and model, not on input tokens.",
            },
            "processing_status": "success",
            "processing_time_s": elapsed,
        }
