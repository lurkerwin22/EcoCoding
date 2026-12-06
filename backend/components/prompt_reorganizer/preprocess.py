"""Step 1: deterministic preprocessing.

Normalises whitespace and splits the prompt into ordered units (list items,
sentences, code blocks) while never altering code, URLs or numbers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from backend.utils.text_utils import CODE_BLOCK_RE, normalize_space, split_sentences

_LIST_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
# Conversational filler that carries no task information. Conservative on purpose.
_FILLER_PATTERNS = [
    r"^(?:hi|hello|hey)( there)?[,!.]?\s*",
    r"^(?:please\s+)?(?:can|could|would) you (?:please |kindly )?",
    r"^i (?:would like|want|need) you to ",
    r"^please,?\s+",
    r"^(?:also|additionally|and),?\s+",
    r"^(?:help me|i need (?:some |your )?help)[?.!]*$",
    r"\s*(?:thanks|thank you)(?: (?:so|very) much)?(?: in advance)?[.!]*$",
]
_FILLER_RE = [re.compile(p, re.I) for p in _FILLER_PATTERNS]


@dataclass
class Unit:
    text: str
    order: int
    is_list_item: bool = False
    is_numbered: bool = False
    is_code: bool = False


def strip_filler(text: str) -> str:
    out = text
    for rx in _FILLER_RE:
        out = rx.sub("", out).strip()
    if out and out[0].islower() and out != text:
        out = out[0].upper() + out[1:]
    return out


_STEP_PREFIX_RE = re.compile(r"^(?:first(?:ly)?|then|next|after that|afterwards|finally|lastly),?\s+", re.I)


def strip_step_prefix(text: str) -> str:
    """'Then write the endpoints' -> 'Write the endpoints' (numbering carries the order)."""
    out = _STEP_PREFIX_RE.sub("", text)
    return out[0].upper() + out[1:] if out else text


def preprocess(prompt: str) -> tuple[str, list[Unit]]:
    """Return (normalised_text, ordered units)."""
    codes: list[str] = []

    def _protect(m: re.Match) -> str:
        codes.append(m.group(0))
        return f"\n@@CODE{len(codes) - 1}@@\n"

    protected = CODE_BLOCK_RE.sub(_protect, prompt or "")
    normalised = normalize_space(protected)

    units: list[Unit] = []
    for para in re.split(r"\n\s*\n", normalised):
        for line in para.split("\n"):
            line = line.strip()
            if not line:
                continue
            m = re.fullmatch(r"@@CODE(\d+)@@", line)
            if m:
                units.append(Unit(codes[int(m.group(1))], len(units), is_code=True))
                continue
            lm = _LIST_RE.match(line)
            if lm:
                text = line[lm.end():].strip()
                units.append(Unit(text, len(units), True, bool(re.match(r"\s*\d", line))))
                continue
            line = re.sub(r"^#{1,6}\s+", "", line)  # heading markers become plain text
            for sent in split_sentences(line):
                cleaned = strip_filler(sent)
                if cleaned:
                    units.append(Unit(cleaned, len(units)))
    # restore code in the normalised text for downstream comparison
    for i, code in enumerate(codes):
        normalised = normalised.replace(f"@@CODE{i}@@", code)
    return normalised, units
