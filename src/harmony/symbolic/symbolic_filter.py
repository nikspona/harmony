"""
Symbolic constraint layer for Harmony questionnaire alignment.

Takes Harmony's neural similarity matrix and classifies each cross-instrument
candidate pair into one of three verdicts using Answer Set Programming (ASP):

  MATCH     — structurally compatible; safe to pool in meta-analysis
  UNCERTAIN — positive neural signal but a structural incompatibility to disclose
  BLOCKED   — structurally incoherent regardless of text similarity

Constraints operate on item-level properties extracted from metadata (scale type,
respondent perspective) and instrument-level construct membership from ontology.yaml.
NAF (negation-as-failure) in the blocking rules requires closed-world assumption —
"if adjacency is not asserted, it does not hold".
ASP is used for inference, while the ontology supplies the facts.
"""
from typing import List, Dict, Tuple

from .types import AlignmentDecision, Verdict
from .ontology import SymbolicOntology
from .infer_types import infer_scale_type, infer_perspective

ASP_RULES = """
% adjacent/2 facts injected at runtime from ontology.yaml 

is_blocked(I, J) :- blocked(I, J, _).

% HARD 1: binary vs non-binary
blocked(I, J, binary_ordinal_mismatch) :-
    neural_candidate(I, J), scale_type(I, binary), scale_type(J, T), T != binary.
blocked(I, J, binary_ordinal_mismatch) :-
    neural_candidate(I, J), scale_type(J, binary), scale_type(I, T), T != binary.

% HARD 2: relative anchoring vs absolute
blocked(I, J, relative_anchoring_mismatch) :-
    neural_candidate(I, J),
    scale_type(I, relative_ordinal), scale_type(J, T), T != relative_ordinal.
blocked(I, J, relative_anchoring_mismatch) :-
    neural_candidate(I, J),
    scale_type(J, relative_ordinal), scale_type(I, T), T != relative_ordinal.

% HARD 3: self vs proxy respondent
blocked(I, J, perspective_mismatch) :-
    neural_candidate(I, J), perspective(I, self), perspective(J, proxy).
blocked(I, J, perspective_mismatch) :-
    neural_candidate(I, J), perspective(I, proxy), perspective(J, self).

% HARD 4: disjoint construct domains
blocked(I, J, construct_domain_disjoint) :-
    neural_candidate(I, J),
    construct(I, C1), construct(J, C2), C1 != C2,
    not adjacent(C1, C2), C1 != unknown, C2 != unknown.

% SOFT: adjacent constructs
is_uncertain(I, J) :- uncertain(I, J, _).
uncertain(I, J, adjacent_construct_domains) :-
    neural_candidate(I, J),
    construct(I, C1), construct(J, C2), C1 != C2,
    adjacent(C1, C2), not is_blocked(I, J).

% SOFT: scale cardinality difference > 1 (only when both items have known options)
uncertain(I, J, scale_cardinality_mismatch) :-
    neural_candidate(I, J),
    scale_cardinality(I, N1), N1 > 0,
    scale_cardinality(J, N2), N2 > 0,
    N2 - N1 > 1, not is_blocked(I, J).
uncertain(I, J, scale_cardinality_mismatch) :-
    neural_candidate(I, J),
    scale_cardinality(I, N1), N1 > 0,
    scale_cardinality(J, N2), N2 > 0,
    N1 - N2 > 1, not is_blocked(I, J).

match(I, J) :-
    neural_candidate(I, J), not is_blocked(I, J), not is_uncertain(I, J).

#show blocked/3.
#show uncertain/3.
#show match/2.
"""


def _run_clingo(facts: str, rules: str) -> Dict[Tuple[int, int], dict]:
    """Run the ASP solver and return a verdict dict keyed by (i, j) index pair.

    facts  — grounded ASP facts: scale_type/2, perspective/2, construct/2,
             scale_cardinality/2, neural_candidate/2, adjacent/2
    rules  — ASP_RULES string (hard and soft constraints)

    Returns {(i, j): {"verdict": Verdict, "reasons": [str]}} for all pairs
    that appear in the stable model (match, blocked, or uncertain atoms).
    """
    try:
        import clingo
    except ImportError as exc:
        raise ImportError("clingo is required: pip install clingo") from exc
    solver = clingo.Control(["--warn=none"])
    solver.add("base", [], facts + "\n" + rules)
    solver.ground([("base", [])])

    results: Dict[Tuple[int, int], dict] = {}
    with solver.solve(yield_=True) as handle:
        for model in handle:
            for sym in model.symbols(shown=True):
                name = sym.name
                args = sym.arguments
                if name == "match":
                    i, j = args[0].number, args[1].number
                    results.setdefault((i, j), {"verdict": Verdict.MATCH, "reasons": []})
                elif name == "blocked":
                    i, j = args[0].number, args[1].number
                    reason = str(args[2])
                    entry = results.setdefault((i, j), {"verdict": Verdict.BLOCKED, "reasons": []})
                    entry["verdict"] = Verdict.BLOCKED
                    entry["reasons"].append(reason)
                elif name == "uncertain":
                    i, j = args[0].number, args[1].number
                    reason = str(args[2])
                    entry = results.setdefault((i, j), {"verdict": Verdict.UNCERTAIN, "reasons": []})
                    if entry["verdict"] != Verdict.BLOCKED:
                        entry["verdict"] = Verdict.UNCERTAIN
                    entry["reasons"].append(reason)
    return results


class SymbolicFilter:
    """Post-processing filter that classifies Harmony's neural candidates via ASP rules."""

    def __init__(self, ontology: SymbolicOntology | None = None):
        """Initialise with an optional custom ontology; defaults to ontology.yaml."""
        self.ontology = ontology or SymbolicOntology()

    def apply(self, result, instruments, threshold: float = 0.5) -> List[AlignmentDecision]:
        """Classify all cross-instrument candidate pairs from a Harmony MatchResult.

        result      — output of match_instruments(); provides questions and similarity matrix
        instruments — the Instrument objects passed to match_instruments()
        threshold   — minimum |cosine score| to consider a pair a neural candidate

        Returns a list of AlignmentDecision objects sorted by descending |score|.
        Pairs below threshold or within the same instrument are not evaluated.
        """
        questions = result.questions
        matrix = result.similarity_with_polarity
        id_to_name = {i.instrument_id: i.instrument_name for i in instruments}

        facts = []
        for idx, q in enumerate(questions):
            name = id_to_name.get(q.instrument_id, "")
            constructs = self.ontology.infer_constructs(name, getattr(q, "topics_auto", None))
            scale = infer_scale_type(q.options or [])
            perspective = infer_perspective(q.question_text or "")

            facts.append(f"scale_type({idx}, {scale.value}).")
            facts.append(f"scale_cardinality({idx}, {len(q.options or [])}).")
            facts.append(f"perspective({idx}, {perspective.value}).")
            for c in constructs:
                facts.append(f"construct({idx}, {c}).")

        n = len(questions)
        for i in range(n):
            for j in range(i + 1, n):
                if (abs(matrix[i, j]) >= threshold
                        and questions[i].instrument_id != questions[j].instrument_id):
                    facts.append(f"neural_candidate({i}, {j}).")

        all_facts = "\n".join(facts) + "\n" + self.ontology.to_asp_facts()
        raw = _run_clingo(all_facts, ASP_RULES)

        decisions = [
            AlignmentDecision(
                q1_idx=i, q2_idx=j,
                q1_text=questions[i].question_text,
                q2_text=questions[j].question_text,
                q1_instrument=id_to_name.get(questions[i].instrument_id, ""),
                q2_instrument=id_to_name.get(questions[j].instrument_id, ""),
                neural_score=float(matrix[i, j]),
                verdict=info["verdict"],
                constraints_fired=info["reasons"],
            )
            for (i, j), info in raw.items()
        ]
        return sorted(decisions, key=lambda d: -abs(d.neural_score))
