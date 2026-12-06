"""Layout-aware PDF -> Markdown (pdfplumber).

Plain text extraction loses the structure a model needs: headings become ordinary
lines and tables collapse into one value per line. This converter keeps it:

* tables found by pdfplumber become Markdown pipe tables, placed where they sit on the page;
* lines set in a larger font than the body text become headings (#, ##, ###);
* bullet glyphs (•, ▪, -, *) become Markdown list items;
* lines are re-joined into paragraphs.

Scanned PDFs have no text layer; they return "" and the caller falls back / reports it.
"""
from __future__ import annotations

import io
import re
from collections import Counter

BULLET = re.compile(r"^\s*[•▪◦●■\-*–]\s+")


def _cell(v) -> str:
    return re.sub(r"\s+", " ", str(v or "")).replace("|", "\\|").strip()


def table_to_markdown(rows: list[list]) -> str:
    rows = [[_cell(c) for c in r] for r in rows if r and any(_cell(c) for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    head, body = rows[0], rows[1:]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * width]
    out += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(out)


def _lines(words: list[dict]) -> list[dict]:
    """Group words into visual lines (same baseline)."""
    lines: list[dict] = []
    for w in sorted(words, key=lambda w: (round(w["top"]), w["x0"])):
        if lines and abs(lines[-1]["top"] - w["top"]) <= 2.5:
            lines[-1]["words"].append(w)
        else:
            lines.append({"top": w["top"], "bottom": w["bottom"], "words": [w]})
    for ln in lines:
        ln["words"].sort(key=lambda w: w["x0"])
        ln["text"] = " ".join(w["text"] for w in ln["words"]).strip()
        ln["size"] = round(max(w.get("size", 0) for w in ln["words"]), 1)
        ln["bold"] = all("bold" in (w.get("fontname") or "").lower() for w in ln["words"])
        ln["bottom"] = max(w["bottom"] for w in ln["words"])
        # split into cells where the horizontal gap is much wider than a space (borderless tables)
        cells, cur = [], [ln["words"][0]]
        for a, b in zip(ln["words"], ln["words"][1:]):
            if b["x0"] - a["x1"] > max(ln["size"] * 0.8, 5):
                cells.append(cur)
                cur = []
            cur.append(b)
        cells.append(cur)
        ln["cells"] = [" ".join(w["text"] for w in c) for c in cells]
        ln["starts"] = [c[0]["x0"] for c in cells]
    return lines


def _borderless_tables(lines: list[dict]) -> list[tuple[float, str, set[int]]]:
    """Runs of >= 2 consecutive lines that all split into the same number (>= 2) of columns."""
    def aligned(a, b):  # every column starts at (nearly) the same x
        return all(abs(x - y) <= 4 for x, y in zip(a["starts"], b["starts"]))

    found, i = [], 0
    while i < len(lines):
        n = len(lines[i]["cells"])
        j = i
        while j + 1 < len(lines) and n >= 2 and len(lines[j + 1]["cells"]) == n and aligned(lines[i], lines[j + 1]):
            j += 1
        run = lines[i:j + 1]
        prose = sum(len(c) for l in run for c in l["cells"]) / max(1, n * len(run)) > 40  # two-column page, not a table
        if n >= 2 and j > i and not prose:
            found.append((lines[i]["top"], table_to_markdown([l["cells"] for l in lines[i:j + 1]]), set(range(i, j + 1))))
            i = j + 1
        else:
            i += 1
    return found


def _gutter(words: list[dict], width: float) -> float | None:
    """x of an empty 8pt-wide vertical strip in the middle of the page that splits most text lines
    into a left and a right part (two-column layout), else None. Only a few lines (titles) may cross it."""
    if len(words) < 40:
        return None
    rows: dict[int, list[dict]] = {}
    for w in words:
        rows.setdefault(round(w["top"] / 3), []).append(w)
    rows_l = list(rows.values())
    best, best_cross = None, None
    for k in range(int(width * 0.35), int(width * 0.65), 2):
        cross = sum(1 for r in rows_l if any(w["x0"] < k + 8 and w["x1"] > k for w in r))
        left = sum(1 for r in rows_l if any(w["x1"] <= k for w in r))
        right = sum(1 for r in rows_l if any(w["x0"] >= k + 8 for w in r))
        if left < 0.4 * len(rows_l) or right < 0.4 * len(rows_l) or min(left, right) < 5:
            continue
        if best_cross is None or cross < best_cross:
            best, best_cross = k + 4, cross
    return best if best_cross is not None and best_cross <= 0.1 * len(rows_l) else None


def pdf_to_markdown(data: bytes) -> str:
    import pdfplumber

    blocks: list[tuple] = []  # (page, top, kind, payload)
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for pno, page in enumerate(pdf.pages):
            tables = page.find_tables()
            boxes = [t.bbox for t in tables]
            for t in tables:
                md = table_to_markdown(t.extract())
                if md:
                    blocks.append((pno, (0, t.bbox[1]), "table", md))

            def outside(w, boxes=boxes):
                cx, cy = (w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2
                return not any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes)

            words = [w for w in page.extract_words(extra_attrs=["size", "fontname"], keep_blank_chars=False) if outside(w)]
            g = _gutter(words, page.width)
            if g is None:
                columns = [(0, words)]
            else:  # read the left column top-to-bottom, then the right one; full-width lines (titles) first
                span = [w for w in words if w["x0"] < g < w["x1"]]
                columns = [(0, span), (1, [w for w in words if w["x1"] <= g]), (2, [w for w in words if w["x0"] >= g])]
            for col, cwords in columns:
                plines = [ln for ln in _lines(cwords) if ln["text"]]
                used: set[int] = set()
                for top, md, idx in _borderless_tables(plines):
                    blocks.append((pno, (col, top), "table", md))
                    used |= idx
                for k, ln in enumerate(plines):
                    if k not in used:
                        blocks.append((pno, (col, ln["top"]), "line", ln))
    lines = [b[3] for b in blocks if b[2] == "line"]
    if not lines and not any(b[2] == "table" for b in blocks):
        return ""
    body = Counter(round(l["size"]) for l in lines for _ in l["words"]).most_common(1)[0][0] if lines else 0
    sizes = sorted({l["size"] for l in lines if l["size"] >= body * 1.15}, reverse=True)
    level = {s: min(i + 1, 3) for i, s in enumerate(sizes)}

    out: list[str] = []
    para: list[str] = []
    prev = None

    def flush():
        if para:
            out.append(" ".join(para))
            para.clear()

    for pno, (col, top), kind, payload in sorted(blocks, key=lambda b: (b[0], b[1])):
        if kind == "table":
            flush()
            out.append(payload)
            prev = None
            continue
        ln = payload
        text = ln["text"]
        is_heading = ln["size"] in level or (ln["bold"] and len(text) < 90 and not text.endswith((".", ",", ";")))
        if is_heading and len(text) < 160:
            flush()
            out.append("#" * (level.get(ln["size"], 3) if ln["size"] in level else 3) + " " + text)
            prev = None
        elif BULLET.match(text):
            flush()
            item = "- " + BULLET.sub("", text)
            if prev == "bullet" and out and out[-1].startswith("- "):
                out[-1] += "\n" + item  # keep consecutive bullets in one tight list
            else:
                out.append(item)
            prev = "bullet"
        else:
            gap = prev is not None and prev != "bullet" and (top - prev > ln["size"] * 1.6 or top < prev)
            if prev == "bullet" and out and out[-1].startswith("- ") and text[:1].islower():
                out[-1] += " " + text  # wrapped bullet line
                prev = "bullet"
                continue
            if gap:
                flush()
            if para and para[-1].endswith("-") and not para[-1].endswith(" -"):
                para[-1] = para[-1][:-1] + text  # de-hyphenate
            else:
                para.append(text)
            prev = ln["bottom"]
    flush()
    return "\n\n".join(out).strip() + "\n"
