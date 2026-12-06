"""Step 3: Markdown cleanup (pure Python). Never touches table cell values or numbers."""
from __future__ import annotations

import re

_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


def _clean_table_row(line: str) -> str:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    cells = ["" if c.lower() in {"nan", "none", "unnamed: 0"} or re.fullmatch(r"unnamed: \d+", c.lower()) else c for c in cells]
    return "| " + " | ".join(cells) + " |"


def clean_markdown(md: str) -> str:
    md = md.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)  # converter comments (e.g. slide numbers)
    out: list[str] = []
    for raw in md.split("\n"):
        line = raw.rstrip()
        if _TABLE_SEP.match(line) and "|" in line:
            n = line.strip().strip("|").count("|") + 1
            out.append("|" + "|".join(["---"] * n) + "|")
            continue
        if _TABLE_ROW.match(line):
            out.append(_clean_table_row(line))
            continue
        line = re.sub(r"^(#{1,6})([^#\s])", r"\1 \2", line)  # '#Title' -> '# Title'
        line = re.sub(r"^\s*[•●▪–]\s+", "- ", line)  # odd bullets -> '-'
        line = re.sub(r"[ \t]{2,}", " ", line) if not line.startswith("    ") else line
        # drop lines that are only page-break / decoration artefacts
        if re.fullmatch(r"\s*(?:-{3,}|_{3,}|\*{3,}|\f)\s*", line) and out and out[-1].strip() == "":
            continue
        out.append(line)
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # remove exact duplicate consecutive paragraphs (headers/footers repeated per page)
    paras = text.split("\n\n")
    deduped = [p for i, p in enumerate(paras) if i == 0 or p.strip() != paras[i - 1].strip()]
    return "\n\n".join(deduped).strip() + "\n"
