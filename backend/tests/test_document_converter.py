import io

import pytest

from backend.components.document_converter.detector import detect
from backend.components.document_converter.pipeline import convert_document
from backend.core.exceptions import ConversionFailed, FileTooLarge, UnsupportedFileType


def _docx() -> bytes:
    import docx
    d = docx.Document()
    d.add_heading("Project Plan", 1)
    d.add_paragraph("Budget is 4500 EUR.")
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text, t.cell(1, 0).text, t.cell(1, 1).text = "Item", "Cost", "GPU", "1200"
    buf = io.BytesIO(); d.save(buf); return buf.getvalue()


def _pptx() -> bytes:
    import pptx
    p = pptx.Presentation()
    s = p.slides.add_slide(p.slide_layouts[1])
    s.shapes.title.text = "Results"
    s.placeholders[1].text = "Energy down 37%"
    buf = io.BytesIO(); p.save(buf); return buf.getvalue()


def _xlsx() -> bytes:
    import openpyxl
    wb = openpyxl.Workbook(); ws = wb.active
    ws.append(["model", "wh"]); ws.append(["m1", 0.42])
    buf = io.BytesIO(); wb.save(buf); return buf.getvalue()


def _pdf(text_lines=("Quarterly Report 2026", "Energy use fell by 12.5 percent.")) -> bytes:
    stream = b"BT /F1 18 Tf 72 720 Td " + b" 0 -30 Td ".join(b"(" + t.encode() + b") Tj" for t in text_lines) + b" ET"
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out)); out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    x = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % o for o in offs)
    return out + b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, x)


def test_docx_headings_and_tables():
    r = convert_document(_docx(), "plan.docx")
    assert r.detected_type == "docx" and "# Project Plan" in r.markdown
    assert "| GPU | 1200 |" in r.markdown and "4500" in r.markdown
    assert r.validation.tables >= 1


def test_pptx():
    r = convert_document(_pptx(), "deck.pptx")
    assert "# Results" in r.markdown and "37%" in r.markdown
    assert "<!--" not in r.markdown
    assert any("images" in w.lower() for w in r.warnings)  # honest about non-text content


def test_xlsx_table():
    r = convert_document(_xlsx(), "sheet.xlsx")
    assert "| m1 | 0.42 |" in r.markdown and r.validation.checks["has_table"]


def test_pdf_text():
    r = convert_document(_pdf(), "report.pdf")
    assert "Quarterly Report 2026" in r.markdown and "12.5" in r.markdown


def test_csv_and_txt():
    assert "| a | b |" in convert_document(b"a,b\n1,2\n", "data.csv").markdown
    assert convert_document(b"plain text here", "notes.txt").markdown.strip() == "plain text here"


def test_extension_is_not_trusted():
    r = convert_document(_docx(), "fake.pdf")
    assert r.detected_type == "docx" and not r.extension_matches_content


def test_unsupported_and_corrupted():
    with pytest.raises(UnsupportedFileType):
        detect(b"\x00\x01\x02binary\x00", "x.bin")
    with pytest.raises(UnsupportedFileType):
        detect(b"PK\x03\x04garbage-not-a-zip", "broken.docx")
    with pytest.raises(ConversionFailed):
        convert_document(b"%PDF-1.4 truncated garbage", "bad.pdf")


def test_empty_document():
    with pytest.raises(UnsupportedFileType):
        convert_document(b"", "empty.txt")
    with pytest.raises(ConversionFailed):
        convert_document(b"   \n\n  ", "blank.txt")


def test_size_limit(monkeypatch):
    monkeypatch.setenv("MAX_UPLOAD_MB", "0.0001")
    from backend.core.config import get_settings
    get_settings.cache_clear()
    with pytest.raises(FileTooLarge):
        convert_document(b"x" * 1000, "big.txt")


def test_image_without_ocr_is_reported():
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 50
    with pytest.raises(ConversionFailed, match="OCR"):
        convert_document(png, "scan.png")


def _report_pdf(two_columns: bool = False) -> bytes:
    rl = pytest.importorskip("reportlab")  # noqa: F841 - only used to build test PDFs
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import BaseDocTemplate, Frame, PageTemplate, Paragraph, SimpleDocTemplate, Table
    st, buf = getSampleStyleSheet(), io.BytesIO()
    if two_columns:
        w = (A4[0] - 144) / 2 - 6
        d = BaseDocTemplate(buf, pagesize=A4)
        d.addPageTemplates([PageTemplate(frames=[Frame(72, 72, w, A4[1] - 144), Frame(84 + w, 72, w, A4[1] - 144)])])
        d.build([Paragraph(f"Paragraph {k} starts here. " + "Models differ in energy use per query. " * 6, st["Normal"])
                 for k in range(14)])
    else:
        SimpleDocTemplate(buf, pagesize=A4).build([
            Paragraph("Green AI Report", st["Title"]), Paragraph("Results by model", st["Heading2"]),
            Table([["Model", "Queries", "Energy (Wh)"], ["Small", "12,400", "0.9"], ["Large", "3,100", "10.2"]]),
            Paragraph("Next steps", st["Heading2"]), Paragraph("- Cache repeated answers", st["Normal"]),
            Paragraph("- Shift batch jobs", st["Normal"])])
    return buf.getvalue()


def test_pdf_keeps_headings_tables_and_lists():
    r = convert_document(_report_pdf(), "report.pdf")
    md = r.markdown
    assert r.backend == "pdfplumber-layout" and r.detected_type == "pdf"
    assert "# Green AI Report" in md and "## Results by model" in md
    assert "| Model | Queries | Energy (Wh) |" in md and "| Small | 12,400 | 0.9 |" in md
    assert "- Cache repeated answers\n- Shift batch jobs" in md


def test_pdf_two_columns_read_in_order():
    md = convert_document(_report_pdf(two_columns=True), "paper.pdf").markdown
    order = [md.find(f"Paragraph {k} starts") for k in range(14)]
    assert all(i >= 0 for i in order) and order == sorted(order)
    assert "|" not in md  # prose columns are not mistaken for a table
