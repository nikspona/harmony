from __future__ import annotations
import re
from typing import List

from .types import ScaleType, Perspective


def infer_scale_type(options: List[str]) -> ScaleType:
    if len(options) == 2:
        return ScaleType.BINARY
    if any("than usual" in o.lower() or "as usual" in o.lower() for o in options):
        return ScaleType.RELATIVE_ORDINAL
    return ScaleType.ORDINAL


def infer_perspective(question_text: str) -> Perspective:
    proxy = re.compile(r'\bmy child\b|\bhe/she\b|\bhim/her\b|\bhis/her\b', re.I)
    return Perspective.PROXY if proxy.search(question_text) else Perspective.SELF
