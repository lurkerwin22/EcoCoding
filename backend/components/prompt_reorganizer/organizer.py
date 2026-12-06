"""Step 3: organise extracted items (pure Python).

Groups items by section in a fixed logical order, keeps original order inside a
section, removes exact/near-exact duplicates and never adds content.
"""
from __future__ import annotations

from backend.components.prompt_reorganizer.schemas import Extraction, InfoItem
from backend.utils.text_utils import normalized_key

SECTION_ORDER: list[tuple[str, tuple[str, ...]]] = [
    ("Role", ("role",)),
    ("Objective", ("objective",)),
    ("Context", ("context", "other")),
    ("Inputs", ("input",)),
    ("Requirements", ("requirement",)),
    ("Constraints", ("constraint",)),
    ("Workflow", ("workflow_step",)),
    ("Expected Output", ("output",)),
    ("Evaluation Criteria", ("evaluation",)),
    ("Examples", ("example",)),
    ("Code", ("code",)),
]


def organize(extraction: Extraction) -> dict[str, list[InfoItem]]:
    seen: set[str] = set()
    unique: list[InfoItem] = []
    for item in sorted(extraction.items, key=lambda i: i.order):
        key = item.text if item.category == "code" else normalized_key(item.text) or item.text.lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)

    sections: dict[str, list[InfoItem]] = {}
    for title, cats in SECTION_ORDER:
        members = [i for i in unique if i.category in cats]
        if members:
            sections[title] = members
    return sections
