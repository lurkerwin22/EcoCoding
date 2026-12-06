"""Small deterministic text helpers shared by components."""
from __future__ import annotations

import math
import re
from collections import Counter

NUMBER_RE = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?%?")
URL_RE = re.compile(r"https?://[^\s)>\]]+")
CODE_BLOCK_RE = re.compile(r"```.*?```", re.S)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
WORD_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9+#._-]*")

STOPWORDS = frozenset(
    """a an the and or but if then else of to in on at for with by from as is are was were be been being
    it its this that these those i you he she we they me my your our their them us do does did done
    can could would should will shall may might must have has had not no yes so very just also too
    please kindly about into over under than more most some any all each every such what which who whom
    how when where why there here up down out off again further once only own same few other both
    i'm i'd i'll you're we're it's let's want like need make get""".split()
)


def normalize_space(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    text = re.sub(r"[  ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def numbers_in(text: str) -> set[str]:
    return {n.rstrip(".,").replace(",", "") for n in NUMBER_RE.findall(text or "")}


def urls_in(text: str) -> set[str]:
    return {u.rstrip(".,;") for u in URL_RE.findall(text or "")}


def code_blocks_in(text: str) -> list[str]:
    return CODE_BLOCK_RE.findall(text or "")


def keywords(text: str) -> list[str]:
    out = []
    for w in WORD_RE.findall(text or ""):
        w = w.lower().rstrip("._-")
        if w and w not in STOPWORDS and (len(w) > 2 or w[0].isdigit()):
            out.append(w)
    return out


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def cosine_tf(a: str, b: str) -> float:
    """Bag-of-words cosine similarity; used as an offline fallback for embeddings."""
    ca, cb = Counter(keywords(a)), Counter(keywords(b))
    if not ca or not cb:
        return 0.0
    dot = sum(ca[k] * cb[k] for k in ca.keys() & cb.keys())
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb)


def normalized_key(text: str) -> str:
    return " ".join(keywords(text))
