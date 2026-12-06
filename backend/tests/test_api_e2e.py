import io

from fastapi.testclient import TestClient

from backend.main import app

from backend.tests.test_prompt_reorganizer import COMPLEX as LONG_PROMPT


def test_health_and_docs():
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/docs").status_code == 200
    assert "/api/v1/optimization/run" in c.get("/openapi.json").json()["paths"]


def test_prompt_endpoint_and_validation_errors():
    c = TestClient(app)
    r = c.post("/api/v1/prompts/optimize", json={"prompt": LONG_PROMPT})
    assert r.status_code == 200 and r.json()["validation_status"] == "success"
    assert c.post("/api/v1/prompts/optimize", json={"prompt": ""}).status_code == 422
    assert c.post("/api/v1/prompts/optimize", json={"prompt": "   "}).json()["error"]["code"] == "validation_failed"


def test_document_upload_and_unsupported():
    c = TestClient(app)
    r = c.post("/api/v1/documents/convert", files={"file": ("d.csv", io.BytesIO(b"a,b\n1,2\n"), "text/csv")})
    assert r.status_code == 200 and "| 1 | 2 |" in r.json()["markdown"]
    bad = c.post("/api/v1/documents/convert", files={"file": ("x.bin", io.BytesIO(b"\x00\x01\x02"), "application/octet-stream")})
    assert bad.status_code == 415


def test_full_pipeline_end_to_end():
    c = TestClient(app)
    cid = c.post("/api/v1/context/conversations").json()["conversation_id"]
    c.post(f"/api/v1/context/conversations/{cid}/messages", json={"role": "user", "content": "Always use type hints in Python code."})
    c.post("/api/v1/documents/convert", data={"conversation_id": cid},
           files={"file": ("spec.md", io.BytesIO(b"# Schema\nTasks table has id, title, due_date."), "text/markdown")})
    r = c.post("/api/v1/optimization/run", json={"prompt": LONG_PROMPT, "conversation_id": cid})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["processing_status"] == "success"
    assert body["optimized_prompt"].startswith("## ")
    assert body["selected_model"]["model"] and body["ranked_models"]
    assert body["environmental_estimates"]["savings_vs_baseline"]["energy_wh"]["saving_pct"] is not None
    assert body["token_statistics"]["prompt"]["original_tokens"] > 0
    assert body["execution"]["status"] == "not_requested"
    # history was persisted and analytics aggregate it
    conv = c.get(f"/api/v1/context/conversations/{cid}").json()
    assert len(conv["messages"]) == 2
    ov = c.get("/api/v1/analytics/overview").json()
    assert ov["runs"] == 1 and ov["estimated_impact"]["energy_wh"]["saving_pct"] is not None
    assert c.get("/api/v1/analytics/history").json()[0]["prompt_text"] is None  # not stored by default


def _pdf_bytes() -> bytes:
    """Minimal one-page PDF with real text, built by hand (no extra dependency)."""
    text = "BT /F1 14 Tf 72 720 Td (Quarterly report: revenue grew 42 percent in Q3.) Tj ET"
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            f"<< /Length {len(text)} >>\nstream\n{text}\nendstream", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode() + b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


def test_pdf_is_converted_to_markdown_and_sent_with_the_prompt():
    c = TestClient(app)
    cid = c.post("/api/v1/context/conversations").json()["conversation_id"]
    up = c.post("/api/v1/documents/convert", data={"conversation_id": cid},
                files={"file": ("report.pdf", io.BytesIO(_pdf_bytes()), "application/pdf")})
    assert up.status_code == 200, up.text
    d = up.json()
    assert d["detected_type"] == "pdf" and d["document_id"] and d["conversation_id"] == cid
    assert "revenue grew 42 percent" in d["markdown"]
    r = c.post("/api/v1/optimization/run", json={"prompt": "What does the report say about revenue?",
                                                 "conversation_id": cid, "attached_document_ids": [d["document_id"]]})
    assert r.status_code == 200, r.text
    body = r.json()
    sent = body["model_input"][-1]["content"]
    assert "revenue grew 42 percent" in sent and "%PDF" not in sent  # Markdown, never the raw PDF
    assert sent.index("report.pdf") < sent.index("What does the report say about revenue?")
    assert body["context"]["attached_documents"][0]["complete"] is True


def test_compare_and_dataset_status():
    c = TestClient(app)
    r = c.post("/api/v1/analytics/compare", json={"prompt": LONG_PROMPT, "output_length": "medium"}).json()
    assert r["baseline"]["model"] and r["optimized"]["model"]
    st = c.get("/api/v1/router/dataset/status").json()
    assert st["models"] == 8
    assert len(c.get("/api/v1/router/models?output_length=short").json()) == 8


def test_missing_dataset_returns_503(monkeypatch, tmp_path):
    monkeypatch.setenv("DATASET_PATH", str(tmp_path / "missing.csv"))
    from backend.core.config import get_settings
    get_settings.cache_clear()
    c = TestClient(app)
    r = c.post("/api/v1/router/select", json={"optimized_prompt": "hello"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "dataset_unavailable"


def test_frontend_served_with_real_adapter():
    c = TestClient(app)
    r = c.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "/api/v1/optimization/run" in r.text and "DEMO ADAPTER" not in r.text
    models = c.get("/api/v1/router/models?output_length=medium").json()
    assert all("active" in m for m in models)
