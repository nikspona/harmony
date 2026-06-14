# Harmony Symbolic Constraint Layer

A neuro-symbolic extension to [Harmony](https://harmonydata.ac.uk) that adds structured alignment decisions on top of Harmony's neural similarity scores.

Harmony tells you how similar two questionnaire items are. This layer tells you whether that similarity is methodologically valid for pooling data across studies.

---

## The problem

Harmony produces a cosine similarity matrix. A score of 0.87 between two items means their text is similar — it says nothing about whether those items can be pooled in a meta-analysis. Structural incompatibilities are invisible to a neural model:

| Harmony score | Pair | Problem |
|---|---|---|
| 0.909 | SCARED adult "I get stomachaches at school" ↔ SCARED child "My child gets stomachaches at school" | Self-report vs proxy-report — different measurement perspectives |
| 0.799 | CES-D "I felt depressed" ↔ GHQ-12 "Been feeling unhappy and depressed?" | Absolute frequency scale vs relative anchoring ("than usual") |
| 0.671 | GAD-7 "Restless" ↔ ADHD "How often do you feel restless?" | Different construct domains — anxiety vs ADHD |

All three would be proposed as matches by Harmony. None should be pooled.

---

## What this layer adds

Takes Harmony's `MatchResult` and outputs typed `AlignmentDecision` objects:

- **MATCH** — structurally sound, safe to pool
- **UNCERTAIN** — neural evidence positive but structural incompatibility present; disclose to researcher
- **BLOCKED** — structurally incoherent regardless of text similarity; do not pool

Each decision carries formal justification (which constraint fired and why), serializable as a KG edge.

---

## Architecture

```
PDF/Excel/Google Forms
        ↓
   Harmony core          ← unchanged
   (sentence-transformers → NxN similarity matrix)
        ↓
  SymbolicFilter         ← this layer
   ├── extractors.py     scale type + perspective from item metadata
   ├── ontology.yaml     construct taxonomy + adjacency graph
   └── filter.py         ASP rules (clingo) → MATCH/UNCERTAIN/BLOCKED
        ↓
  List[AlignmentDecision]
  alignment_graph.json
```

The symbolic layer is a pure post-processing step. Zero changes to Harmony core.

---

## Constraints

**Hard (→ BLOCKED):**
- `binary_ordinal_mismatch` — Yes/No instrument vs Likert scale
- `relative_anchoring_mismatch` — "than usual" anchoring (GHQ-12) vs absolute frequency
- `perspective_mismatch` — self-report vs proxy-report (parent-completed)
- `construct_domain_disjoint` — instruments measure explicitly disjoint constructs (e.g. ADHD vs anxiety)

**Soft (→ UNCERTAIN):**
- `adjacent_construct_domains` — constructs overlap epidemiologically (depression ↔ anxiety) but aren't identical
- `scale_cardinality_mismatch` — number of response options differs by more than 1

---

## Quickstart

```bash
pip install clingo pyyaml
```

```python
from harmony.matching.default_matcher import match_instruments
from harmony.symbolic import SymbolicFilter

result = match_instruments(instruments)
decisions = SymbolicFilter().apply(result, instruments, threshold=0.5)

for d in decisions:
    print(d.verdict, d.neural_score, d.constraints_fired)
    print(" Q1:", d.q1_text)
    print(" Q2:", d.q2_text)
```

---

## Run the demo and evaluation

```bash
# Counterexample demo — shows 4 confirmed Harmony false positives corrected
python test_symbolic.py

# Precision/recall against labeled gold dataset (517 pairs, 3 verdict classes)
python build_gold.py   # build gold_dataset.json
python evaluate.py     # print results table + confusion matrices
```

---

## Evaluation results (threshold=0.4)

| System | MATCH F1 | BLOCKED F1 | UNCERTAIN F1 | Accuracy |
|---|---|---|---|---|
| Harmony-only | 0.73 | 0.00 | 0.00 | 0.578 |
| Harmony+Symbolic | 0.86 | 1.00 | 1.00 | 0.809 |

Precision is 1.00 across all classes at all thresholds — the symbolic layer never wrongly blocks a valid pair. Recall drop at higher thresholds is Harmony's embedding limit, not symbolic errors (confirmed via confusion matrices: all misses go to NOT_PROPOSED, never to wrong verdict).

---

## File structure

```
src/harmony/symbolic/
    __init__.py       public API
    types.py          ScaleType, Perspective, Verdict, AlignmentDecision
    ontology.yaml     instrument→construct map + adjacency graph (+ LOINC/Cognitive Atlas URIs)
    ontology.py       SymbolicOntology: loads YAML, emits ASP facts
    extractors.py     infer_scale_type(), infer_perspective() from item metadata
    filter.py         SymbolicFilter + ASP_RULES + _run_clingo()
    owl_ontology.py   OwlOntology(SymbolicOntology) — production OWL/rdflib backend

test_symbolic.py      counterexample demo
build_gold.py         labeled gold dataset construction (517 pairs)
evaluate.py           precision/recall evaluation vs Harmony-only baseline
alignment_graph.json  output correspondence graph (KG edges)
```

---

## Production extension: OWL backend

`ontology.yaml` already carries external URIs (`loinc_panel`, `cognitive_atlas_uri`) that map 1:1 to OWL assertions. `OwlOntology(SymbolicOntology)` is a drop-in replacement that reads these URIs and builds an rdflib graph, giving:

- **Subsumption** — `SocialAnxietyDisorder ⊑ AnxietyDisorder` propagates adjacency automatically
- **External grounding** — GAD-7 → `loinc:69737-5`, constructs → Cognitive Atlas URIs
- **Interoperability** — alignments become citable against SNOMED-CT, MeSH, DSM-5

The ASP inference engine stays unchanged — `OwlOntology.to_asp_facts()` emits the same `adjacent/2` facts as the YAML version. Swap the ontology instance; everything else is identical.

```python
from harmony.symbolic.owl_ontology import OwlOntology
from harmony.symbolic import SymbolicFilter

decisions = SymbolicFilter(ontology=OwlOntology()).apply(result, instruments)
```

See `owl_ontology.py` for implementation and `REPORT.md` for the full design rationale.

---

## Relationship to Harmony's validation paper

McElroy et al. (2024, BMC Psychiatry) validate Harmony as a ranking tool (r=0.48 vs empirical item-pair correlations) and explicitly note that "network clustering required manual constraints." This layer formalizes those manual constraints — making them explicit, versioned, and automatically enforced rather than applied ad hoc by each researcher.
