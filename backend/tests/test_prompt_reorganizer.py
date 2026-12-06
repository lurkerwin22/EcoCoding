import pytest

from backend.components.prompt_reorganizer import extractor
from backend.components.prompt_reorganizer.pipeline import reorganize
from backend.components.prompt_reorganizer.preprocess import preprocess
from backend.components.prompt_reorganizer.validator import validate
from backend.core.exceptions import LLMUnavailable, ValidationFailed

COMPLEX = ("Hello! Could you please help me? I would like you to build a REST API in Python with FastAPI for a todo app. "
           "It must support CRUD for tasks and users. Each task should have a title of at most 120 characters and a due date. "
           "Please don't use any ORM, I want raw SQL with PostgreSQL 15. Also, if possible, add pagination with 20 items per page. "
           "First, design the schema. Then write the endpoints. Finally, add pytest tests. "
           "Return the code as a single file. See https://fastapi.tiangolo.com for docs. Thanks so much in advance!")


def test_empty_prompt_rejected():
    with pytest.raises(ValidationFailed):
        reorganize("   ")


def test_simple_prompt_kept_as_is():
    r = reorganize("What is the capital of France?")
    assert r.optimized_prompt == "What is the capital of France?"
    assert r.used_fallback and r.validation_status == "fallback_original"


def test_complex_prompt_structured_and_preserved():
    r = reorganize(COMPLEX)
    assert r.validation_status == "success"
    md = r.optimized_prompt
    for section in ("## Objective", "## Requirements", "## Constraints", "## Workflow", "## Expected Output"):
        assert section in md
    for value in ("120", "15", "20", "https://fastapi.tiangolo.com"):
        assert value in md
    assert "Don't use any ORM" in md            # negation preserved
    assert "_(optional)_" in md                 # optional requirement marked
    assert "Thanks" not in md and "Hello" not in md
    assert r.optimized_tokens <= r.original_tokens * 1.10


def test_code_blocks_preserved_verbatim():
    code = "```python\ndef add(a, b):\n    return a + b\n```"
    prompt = f"Review this function and you must add type hints. Also add a docstring that explains inputs.\n\n{code}\n\nReturn only the final code."
    r = reorganize(prompt)
    assert code in r.optimized_prompt


def test_long_prompt_multiple_requirements():
    reqs = "\n".join(f"- The system must handle case number {i} with limit {i * 10}" for i in range(1, 30))
    r = reorganize(f"Build a validation service in Go.\n{reqs}")
    assert r.validation_status == "success"
    for i in range(1, 30):
        assert str(i * 10) in r.optimized_prompt


def test_validator_detects_lost_numbers_and_negations():
    rep = validate("Never use more than 5 GPUs.", "## Constraints\n- Use GPUs.")
    assert not rep.passed
    assert "5" in rep.missing_numbers
    assert rep.checks["negations_preserved"] is False


def test_failed_llm_extraction_falls_back_to_rules(monkeypatch):
    def boom(*a, **k):
        raise LLMUnavailable("down")
    monkeypatch.setattr(extractor, "llm_extract", boom)
    _, units = preprocess(COMPLEX)
    extraction, method, _ = extractor.extract(COMPLEX, units, use_llm=True)
    assert method == "rule_based" and extraction.items


def test_llm_extraction_that_drops_info_falls_back_to_original(monkeypatch):
    from backend.components.prompt_reorganizer.schemas import Extraction, InfoItem

    def lossy(prompt):
        return Extraction(items=[InfoItem(text="Build an API", category="objective")]), {"model": "fake"}
    monkeypatch.setattr(extractor, "llm_extract", lossy)
    r = reorganize(COMPLEX, use_llm=True)
    assert r.used_fallback and r.optimized_prompt == COMPLEX
    assert not r.validation.passed
