"""
Counterexample demo: runs Harmony then SymbolicFilter on 8 instruments,
prints known failure cases and a summary table, saves alignment_graph.json.

KNOWN_FAILURES contains one handpicked example per constraint type — chosen
to make each failure mode tangible (real question text, real scores). This is
not exhaustive; systematic precision/recall measurement is in evaluate.py.
"""
import json
import os
from pathlib import Path
os.environ["HARMONY_NO_PARSING"] = "1"

from harmony.examples import example_instruments
from harmony.matching.default_matcher import match_instruments
from harmony.symbolic import SymbolicFilter, Verdict

INSTRUMENT_NAMES = [
    "GAD-7 English",
    "CES_D English",
    "SCARED English (adult)",
    "SCARED English (child)",
    "De Jong Gierveld Loneliness Scale English",
    "GHQ 12 English",
    "MacLean Screening Instrument for BPD English",
    "Adult ADHD Self-Report Scale English",
]

def load_instruments():
    instruments = []
    for name in INSTRUMENT_NAMES:
        if name in example_instruments:
            instruments.append(example_instruments[name])
        else:
            matches = [v for k, v in example_instruments.items() if name.lower() in k.lower()]
            if matches:
                instruments.append(matches[0])
            else:
                print(f"  WARNING: instrument not found: {name}")
    return instruments


KNOWN_FAILURES = [
    # (q1_fragment, q2_fragment, expected_verdict, rule)
    ("lonely",              "general sense of emptiness", Verdict.UNCERTAIN, "adjacent_construct_domains"),
    ("nervous",             "nervous",                    Verdict.BLOCKED,   "perspective_mismatch"),
    ("frightened",          "frightened",                 Verdict.BLOCKED,   "perspective_mismatch"),
    ("unhappy and depressed", "depressed",                Verdict.BLOCKED,   "relative_anchoring_mismatch"),
    ("restless",            "how often do you",           Verdict.BLOCKED,   "construct_domain_disjoint"),
]


def find_decision(decisions, frag1, frag2):
    frag1, frag2 = frag1.lower(), frag2.lower()
    for d in decisions:
        t1, t2 = d.q1_text.lower(), d.q2_text.lower()
        if (frag1 in t1 and frag2 in t2) or (frag1 in t2 and frag2 in t1):
            return d
    return None


def main():
    print("Loading instruments...")
    instruments = load_instruments()
    print(f"  Loaded {len(instruments)} instruments")
    for i in instruments:
        print(f"    - {i.instrument_name} ({len(i.questions)} items)")

    print("\nRunning Harmony matching...")
    result = match_instruments(instruments)
    print(f"  Matrix shape: {result.similarity_with_polarity.shape}")

    print("\nRunning SymbolicFilter (threshold=0.5)...")
    sf = SymbolicFilter()
    decisions = sf.apply(result, instruments, threshold=0.5)
    print(f"  Decisions: {len(decisions)}")

    # --- Known failure cases ---
    print("\n" + "="*72)
    print("KNOWN HARMONY FAILURE CASES")
    print("="*72)
    for frag1, frag2, expected, reason in KNOWN_FAILURES:
        d = find_decision(decisions, frag1, frag2)
        if d is None:
            print(f"\n[NOT FOUND] '{frag1}' <-> '{frag2}'")
            continue
        harmony_label = "MATCH (no filter)" if abs(d.neural_score) >= 0.5 else "below threshold"
        status = "OK" if d.verdict == expected else "MISMATCH"
        print(f"\n[{status}] {d.q1_instrument!r}  vs  {d.q2_instrument!r}")
        print(f"  Q1: {d.q1_text[:70]}")
        print(f"  Q2: {d.q2_text[:70]}")
        print(f"  Neural score : {d.neural_score:+.3f}  → Harmony: {harmony_label}")
        print(f"  Symbolic     : {d.verdict.value}  reason: {d.constraints_fired}")

    # --- Summary table ---
    counts = {v: 0 for v in Verdict}
    for d in decisions:
        counts[d.verdict] += 1

    print("\n" + "="*72)
    print("SUMMARY")
    print("="*72)
    print(f"  Total candidates (|score| >= 0.5, cross-instrument): {len(decisions)}")
    print(f"  MATCH     : {counts[Verdict.MATCH]}")
    print(f"  UNCERTAIN : {counts[Verdict.UNCERTAIN]}")
    print(f"  BLOCKED   : {counts[Verdict.BLOCKED]}")

    # --- Save graph ---
    graph = {
        "instruments": [i.instrument_name for i in instruments],
        "edges": [d.to_edge() for d in decisions],
    }
    out = Path(__file__).parent / "alignment_graph.json"
    with open(out, "w") as f:
        json.dump(graph, f, indent=2)
    print(f"\nAlignment graph saved to {out}")


if __name__ == "__main__":
    main()
