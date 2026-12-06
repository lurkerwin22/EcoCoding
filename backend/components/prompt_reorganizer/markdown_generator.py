"""Step 4: Markdown generation from predefined templates (pure Python).

Only sections that have content are emitted, so a simple prompt stays small.
"""
from __future__ import annotations

from backend.components.prompt_reorganizer.schemas import InfoItem

_SINGLE_LINE_SECTIONS = {"Role", "Objective"}


def _bullet(item: InfoItem) -> str:
    suffix = " _(optional)_" if not item.mandatory else ""
    return f"- {item.text}{suffix}"


def generate_markdown(sections: dict[str, list[InfoItem]], technologies: list[str] | None = None) -> str:
    lines: list[str] = []
    for title, items in sections.items():
        lines.append(f"## {title}")
        if title in _SINGLE_LINE_SECTIONS:
            lines.append(" ".join(i.text for i in items))
        elif title == "Workflow":
            lines.extend(f"{n}. {i.text}" for n, i in enumerate(items, 1))
        elif title == "Code":
            lines.extend(i.text for i in items)
        else:
            lines.extend(_bullet(i) for i in items)
        lines.append("")
    # Technologies are only listed when they are not already named in the body
    # (an LLM extraction may surface implicit ones); otherwise it is pure overhead.
    body = "\n".join(lines).lower()
    technologies = [t for t in (technologies or []) if t.lower() not in body]
    if technologies:
        lines += ["## Technologies", ", ".join(dict.fromkeys(technologies)), ""]
    return "\n".join(lines).strip() + "\n"
