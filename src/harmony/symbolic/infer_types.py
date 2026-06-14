"""
Heuristic extractors for item-level structural properties.

These properties are used by the ASP rules to detect incompatibilities between
questionnaire items — independent of text similarity.

Both extractors read response option text and question wording. This makes them transparent,
auditable, but they only cover known patterns.
"""
import re
from typing import List

from .types import ScaleType, Perspective


def infer_scale_type(options: List[str]) -> ScaleType:
    """Classify the response scale type from a list of option strings.

    BINARY          — exactly 2 options (Yes/No instruments like MacLean BPD)
    RELATIVE_ORDINAL — options anchored relative to baseline ("than usual", "as usual");
                       characteristic of GHQ-12, incompatible with absolute-frequency scales
    ORDINAL         — default for all other multi-point scales (Likert, numeric)
    """
    if len(options) == 2:
        return ScaleType.BINARY
    if any("than usual" in o.lower() or "as usual" in o.lower() for o in options):
        return ScaleType.RELATIVE_ORDINAL
    return ScaleType.ORDINAL


def infer_perspective(question_text: str) -> Perspective:
    """Detect whether the question is self-report or proxy-report (parent/carer completing on behalf of a child).

    PROXY — question refers to a third person ("my child", "he/she", "him/her", "his/her");
            characteristic of child-report instruments like SCARED (child version)
    SELF  — default; respondent reports on their own experience
    """
    proxy = re.compile(r'\bmy child\b|\bhe/she\b|\bhim/her\b|\bhis/her\b', re.I)
    return Perspective.PROXY if proxy.search(question_text) else Perspective.SELF
