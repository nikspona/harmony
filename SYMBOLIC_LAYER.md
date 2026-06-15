# Harmony Symbolic Constraint Layer

POC for neuro-symbolic extension to [Harmony](https://harmonydata.ac.uk) that adds structured alignment decisions on top of Harmony's neural similarity scores.

Harmony tells you how similar two questionnaire items are. This symbolic layer tells you whether that similarity is methodologically valid for pooling data across studies.

---

## The problem

Harmony produces a cosine similarity matrix. A score of 0.87 between two items means their text is similar. Structural incompatibilities are invisible to a neural model:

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
   ├── infer_types.py        scale type + perspective from item metadata
   ├── ontology.yaml         construct taxonomy + adjacency graph [DOMAIN KNOWLEDGE]
   └── symbolic_filter.py    ASP rules (clingo) → MATCH/UNCERTAIN/BLOCKED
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

Requires **Python 3.10.11** — `torch==2.2.2` is not available for Python 3.12+ on PyPI. The Docker image and the conda install below both pin 3.10.11.

### Docker (recommended)

```bash
git clone https://github.com/nikspona/harmony
cd harmony
docker compose build
docker compose run --rm symbolic-demo
```

Other commands:

```bash
docker compose run --rm symbolic-eval          # precision/recall evaluation
docker compose run --rm harmony                  # full test suite
docker compose run --rm symbolic-demo python -c "from harmony.symbolic import SymbolicFilter; print(SymbolicFilter())"
```

The first run downloads the sentence-transformer model (~500 MB) into the `harmony_models` Docker volume; later runs reuse that cache.

### Local install

```bash
git clone https://github.com/nikspona/harmony
cd harmony
conda create -n harmony-symbolic python=3.10.11 -y
conda activate harmony-symbolic
pip install -e .
pip install clingo pyyaml
```

```python
from harmony.examples import example_instruments
from harmony.matching.default_matcher import match_instruments
from harmony.symbolic import SymbolicFilter

instruments = [example_instruments["GAD-7 English"], example_instruments["CES_D English"]]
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
python src/harmony/symbolic/evaluation/test_symbolic.py

# Precision/recall against labeled gold dataset (517 pairs, 3 verdict classes)
python src/harmony/symbolic/evaluation/build_test_dataset.py   # build test_dataset.json
python src/harmony/symbolic/evaluation/evaluate.py     # print results table + confusion matrices
```

---

## Evaluation results

517 labeled pairs across 3 verdict classes. Full output in [`evaluation/evaluation_output.txt`](src/harmony/symbolic/evaluation/evaluation_output.txt).

| System | MATCH F1 | BLOCKED F1 | UNCERTAIN F1 | Accuracy |
|---|---|---|---|---|
| Harmony-only (θ=0.4) | 0.73 | 0.00 | 0.00 | 0.578 |
| Harmony+Symbolic (θ=0.4) | 0.86 | 1.00 | 1.00 | 0.809 |
| Harmony-only (θ=0.5) | 0.72 | 0.00 | 0.00 | 0.544 |
| Harmony+Symbolic (θ=0.5) | 0.83 | 0.90 | 0.88 | 0.731 |

The symbolic layer never wrongly blocks a valid pair. At θ=0.4, Harmony alone proposes 119 pairs that should be BLOCKED as MATCH with no warning.

Recall drops at higher thresholds because Harmony stops proposing pairs, confirmed by confusion matrices where all misses go to NOT_PROPOSED, not to a wrong verdict.

---

## File structure

```
src/harmony/symbolic/
    __init__.py              public API
    types.py                 AlignmentDecision, Verdict, ScaleType, Perspective
    ontology.yaml            instrument→construct map + adjacency graph
    ontology.py              SymbolicOntology: loads ontology.yaml, emits ASP facts
    infer_types.py           infer_scale_type(), infer_perspective() from item metadata
    symbolic_filter.py       SymbolicFilter + ASP rules + clingo solver
    evaluation/
        test_symbolic.py      counterexample demo
        build_test_dataset.py      labeled gold dataset construction (517 pairs)
        evaluate.py           precision/recall evaluation vs Harmony-only baseline
        test_dataset.json     labeled gold dataset (517 pairs, 3 verdict classes)
        alignment_graph.json  output correspondence graph (KG edges)
        evaluation_output.txt evaluation output
```

---

## Production extension: OWL backend

`ontology.yaml` already carries `loinc_panel` and `cognitive_atlas_uri` fields for each instrument and construct. A production backend would replace the YAML loader with an rdflib OWL graph, giving:

- **Subsumption** — `SocialAnxietyDisorder ⊑ AnxietyDisorder` propagates adjacency automatically without manual enumeration
- **External grounding** — instruments link to LOINC registry (`loinc:69737-5` for GAD-7), constructs to Cognitive Atlas URIs
- **Interoperability** — alignments become citable against SNOMED-CT, MeSH, DSM-5
---

## Relationship to Harmony's validation paper

McElroy et al. (2024, BMC Psychiatry) validate Harmony as a ranking tool and explicitly note that "network clustering required manual constraints." This layer formalizes those manual constraints, making them explicit, versioned, and automatically enforced.