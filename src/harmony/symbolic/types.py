from enum import Enum
from dataclasses import dataclass, field
from typing import List


class ScaleType(str, Enum):
    BINARY           = "binary"
    ORDINAL          = "ordinal"
    RELATIVE_ORDINAL = "relative_ordinal"


class Perspective(str, Enum):
    SELF  = "self"
    PROXY = "proxy"


class Verdict(str, Enum):
    MATCH     = "MATCH"
    UNCERTAIN = "UNCERTAIN"
    BLOCKED   = "BLOCKED"


@dataclass
class AlignmentDecision:
    q1_idx:            int
    q2_idx:            int
    q1_text:           str
    q2_text:           str
    q1_instrument:     str
    q2_instrument:     str
    neural_score:      float
    verdict:           Verdict
    constraints_fired: List[str] = field(default_factory=list)

    def to_edge(self) -> dict:
        return {
            "source": {"idx": self.q1_idx, "instrument": self.q1_instrument, "text": self.q1_text},
            "target": {"idx": self.q2_idx, "instrument": self.q2_instrument, "text": self.q2_text},
            "neural_score": self.neural_score,
            "verdict": self.verdict.value,
            "constraints": self.constraints_fired,
        }
