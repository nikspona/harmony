"""
Build a labeled test dataset covering all 6 constraint rules + cross-instrument matches.

MATCH:
  - GAD-7 multilingual same-index pairs (definitional: same item, different language)
  - GAD-7 English vs SCARED adult high-scoring pairs (same construct/scale/perspective,
    selected at score > 0.65 — tests that the system does NOT false-block valid matches)

BLOCKED  (one source per distinct rule):
  - SCARED adult vs child, same-index   → perspective_mismatch
  - GHQ-12 vs CES-D, top pairs          → relative_anchoring_mismatch
  - GHQ-12 vs GAD-7, top pairs          → relative_anchoring_mismatch (different instrument pair)
  - MacLean BPD vs GAD-7, top pairs     → binary_ordinal_mismatch
  - ADHD vs GAD-7, top pairs            → construct_domain_disjoint
  - ADHD vs CES-D, top pairs            → construct_domain_disjoint (different pair)

UNCERTAIN:
  - CES-D vs GAD-7, top pairs           → adjacent_construct_domains (depression ↔ anxiety)
  - CES-D vs De Jong, top pairs         → adjacent_construct_domains (depression ↔ loneliness)
  - SCARED adult vs De Jong, top pairs  → adjacent_construct_domains + scale_cardinality_mismatch
"""
import json
import os
from pathlib import Path
os.environ["HARMONY_NO_PARSING"] = "1"

from harmony.examples import example_instruments
from harmony.matching.default_matcher import match_instruments
from harmony.symbolic import SymbolicFilter, Verdict

GAD7_LANGS = sorted(k for k in example_instruments if "GAD-7" in k or "GAD7" in k)


def make_entry(q1, q2, inst1, inst2, expected_verdict, justification):
    return {
        "q1_instrument": inst1.instrument_name,
        "q1_text":       q1.question_text,
        "q2_instrument": inst2.instrument_name,
        "q2_text":       q2.question_text,
        "expected_verdict":  expected_verdict,
        "justification": justification,
    }


def build_gad7_multilingual_matches():
    """Same-index GAD-7 items across all language pairs — definitional ground truth."""
    entries = []
    for i in range(len(GAD7_LANGS)):
        for j in range(i + 1, len(GAD7_LANGS)):
            inst_a = example_instruments[GAD7_LANGS[i]]
            inst_b = example_instruments[GAD7_LANGS[j]]
            for qa, qb in zip(inst_a.questions, inst_b.questions):
                if qa.question_no == qb.question_no:
                    entries.append(make_entry(
                        qa, qb, inst_a, inst_b,
                        "MATCH",
                        "Same item, different language — definitionally equivalent"
                    ))
    return entries


def build_cross_instrument_matches(score_threshold=0.65, top_n=15):
    """
    GAD-7 English vs SCARED adult: same construct (anxiety), same scale (ordinal),
    same perspective (self-report). High-scoring pairs are genuinely comparable items.
    Tests that the symbolic layer does NOT false-block valid cross-instrument matches.
    Selection criterion: neural score > threshold (independent of symbolic verdict).
    """
    inst_a = example_instruments["GAD-7 English"]
    inst_b = example_instruments["SCARED English (adult)"]
    result = match_instruments([inst_a, inst_b])
    questions = result.questions
    matrix = result.similarity_with_polarity

    pairs = []
    for i, qi in enumerate(questions):
        for j, qj in enumerate(questions):
            if j <= i or qi.instrument_id == qj.instrument_id:
                continue
            score = abs(float(matrix[i, j]))
            if score >= score_threshold:
                pairs.append((score, qi, qj))

    pairs.sort(key=lambda x: -x[0])
    entries = []
    for score, qi, qj in pairs[:top_n]:
        inst_i = inst_a if qi.instrument_id == inst_a.instrument_id else inst_b
        inst_j = inst_a if qj.instrument_id == inst_a.instrument_id else inst_b
        entries.append(make_entry(
            qi, qj, inst_i, inst_j,
            "MATCH",
            f"Same construct (anxiety), ordinal scale, self-report — should not be blocked "
            f"(neural score: {score:.3f})"
        ))
    return entries


def build_scared_perspective_blocks():
    """Same-index SCARED adult vs child — identical text, self vs proxy."""
    adult = example_instruments["SCARED English (adult)"]
    child = example_instruments["SCARED English (child)"]
    return [
        make_entry(qa, qc, adult, child, "BLOCKED",
                   "Identical construct/scale; self-report vs proxy-report — perspective_mismatch")
        for qa, qc in zip(adult.questions, child.questions)
    ]


def build_neural_pairs(inst_name_a, inst_name_b, verdict, justification, threshold=0.3, top_n=10):
    """Top-scoring cross-instrument pairs labeled with the given verdict (BLOCKED or UNCERTAIN)."""
    inst_a = example_instruments[inst_name_a]
    inst_b = example_instruments[inst_name_b]
    result = match_instruments([inst_a, inst_b])
    questions = result.questions
    matrix = result.similarity_with_polarity

    pairs = []
    for i, qi in enumerate(questions):
        for j, qj in enumerate(questions):
            if j <= i or qi.instrument_id == qj.instrument_id:
                continue
            score = abs(float(matrix[i, j]))
            if score >= threshold:
                pairs.append((score, qi, qj))

    pairs.sort(key=lambda x: -x[0])
    entries = []
    for score, qi, qj in pairs[:top_n]:
        inst_i = inst_a if qi.instrument_id == inst_a.instrument_id else inst_b
        inst_j = inst_a if qj.instrument_id == inst_a.instrument_id else inst_b
        entries.append(make_entry(
            qi, qj, inst_i, inst_j,
            verdict,
            f"{justification} (neural score: {score:.3f})"
        ))
    return entries


def verify_against_symbolic(dataset):
    """
    Run symbolic filter on all dataset pairs and flag any mismatches.
    Gold labels are hand-reasoned; symbolic output should agree.
    Mismatches indicate either a labeling error or a rule bug.
    """
    from collections import defaultdict
    needed = set()
    for e in dataset:
        needed.add(e["q1_instrument"])
        needed.add(e["q2_instrument"])

    instruments = [i for i in example_instruments.values() if i.instrument_name in needed]
    result = match_instruments(instruments)
    sf = SymbolicFilter()
    decisions = sf.apply(result, instruments, threshold=0.1)

    lookup = {}
    for d in decisions:
        a = (d.q1_instrument.strip(), d.q1_text.strip())
        b = (d.q2_instrument.strip(), d.q2_text.strip())
        lookup[(min(a, b), max(a, b))] = (d.verdict.value, d.constraints_fired, d.neural_score)

    mismatches = []
    not_proposed = []
    for e in dataset:
        a = (e["q1_instrument"].strip(), e["q1_text"].strip())
        b = (e["q2_instrument"].strip(), e["q2_text"].strip())
        k = (min(a, b), max(a, b))
        if k not in lookup:
            not_proposed.append(e)
        elif lookup[k][0] != e["expected_verdict"]:
            mismatches.append((e, lookup[k]))

    return mismatches, not_proposed, lookup


def main():
    dataset = []

    print("Building GAD-7 multilingual MATCH pairs...")
    e = build_gad7_multilingual_matches()
    dataset.extend(e); print(f"  {len(e)} pairs")

    print("Building GAD-7 vs SCARED adult cross-instrument MATCH pairs...")
    e = build_cross_instrument_matches(score_threshold=0.65, top_n=15)
    dataset.extend(e); print(f"  {len(e)} pairs")

    print("Building SCARED adult vs child perspective BLOCKED pairs...")
    e = build_scared_perspective_blocks()
    dataset.extend(e); print(f"  {len(e)} pairs")

    print("Building GHQ-12 vs CES-D relative-anchoring BLOCKED pairs...")
    e = build_neural_pairs("GHQ 12 English", "CES_D English", "BLOCKED",
        "GHQ-12 uses 'than usual' anchoring; CES-D uses absolute frequency — relative_anchoring_mismatch")
    dataset.extend(e); print(f"  {len(e)} pairs")

    print("Building GHQ-12 vs GAD-7 relative-anchoring BLOCKED pairs...")
    e = build_neural_pairs("GHQ 12 English", "GAD-7 English", "BLOCKED",
        "GHQ-12 uses 'than usual' anchoring; GAD-7 uses absolute frequency — relative_anchoring_mismatch")
    dataset.extend(e); print(f"  {len(e)} pairs")

    print("Building MacLean BPD vs GAD-7 binary-scale BLOCKED pairs...")
    e = build_neural_pairs("MacLean Screening Instrument for BPD English", "GAD-7 English", "BLOCKED",
        "MacLean BPD is Yes/No; GAD-7 is 4-point Likert — binary_ordinal_mismatch")
    dataset.extend(e); print(f"  {len(e)} pairs")

    print("Building ADHD vs GAD-7 construct-disjoint BLOCKED pairs...")
    e = build_neural_pairs("Adult ADHD Self-Report Scale English", "GAD-7 English", "BLOCKED",
        "ADHD construct explicitly disjoint from anxiety — construct_domain_disjoint",
        threshold=0.4, top_n=10)
    dataset.extend(e); print(f"  {len(e)} pairs")

    print("Building ADHD vs CES-D construct-disjoint BLOCKED pairs...")
    e = build_neural_pairs("Adult ADHD Self-Report Scale English", "CES_D English", "BLOCKED",
        "ADHD construct explicitly disjoint from depression — construct_domain_disjoint",
        threshold=0.4, top_n=10)
    dataset.extend(e); print(f"  {len(e)} pairs")

    print("Building CES-D vs GAD-7 adjacent-construct UNCERTAIN pairs...")
    e = build_neural_pairs("CES_D English", "GAD-7 English", "UNCERTAIN",
        "CES-D (depression) vs GAD-7 (anxiety) — adjacent but distinct — adjacent_construct_domains")
    dataset.extend(e); print(f"  {len(e)} pairs")

    print("Building CES-D vs De Jong adjacent-construct UNCERTAIN pairs...")
    e = build_neural_pairs("CES_D English", "De Jong Gierveld Loneliness Scale English", "UNCERTAIN",
        "CES-D (depression) vs De Jong (loneliness) — adjacent but distinct — adjacent_construct_domains")
    dataset.extend(e); print(f"  {len(e)} pairs")

    print("Building SCARED adult vs De Jong adjacent+cardinality UNCERTAIN pairs...")
    e = build_neural_pairs("SCARED English (adult)", "De Jong Gierveld Loneliness Scale English", "UNCERTAIN",
        "SCARED (anxiety,3-pt) vs De Jong (loneliness,5-pt) — adjacent_construct_domains + scale_cardinality_mismatch",
        threshold=0.35, top_n=8)
    dataset.extend(e); print(f"  {len(e)} pairs")

    from collections import Counter
    counts = Counter(e["expected_verdict"] for e in dataset)
    print(f"\nTest dataset: {len(dataset)} pairs")
    for v, n in counts.most_common():
        print(f"  {v:10}: {n}")

    print("\nVerifying dataset labels against symbolic filter...")
    mismatches, not_proposed, _ = verify_against_symbolic(dataset)
    print(f"  Mismatches (label error or rule bug): {len(mismatches)}")
    for e, (sym_v, reasons, score) in mismatches[:5]:
        print(f"    Gold={e['expected_verdict']} Symbolic={sym_v} score={score:.3f}")
        print(f"    {e['q1_instrument']}: {e['q1_text'][:50]}")
        print(f"    {e['q2_instrument']}: {e['q2_text'][:50]}")
        print(f"    reasons: {reasons}")
    print(f"  Not proposed by Harmony at threshold=0.1: {len(not_proposed)}")

    out = Path(__file__).parent / "test_dataset.json"
    with open(out, "w") as f:
        json.dump(dataset, f, indent=2)
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
