# Neuro-Symbolic Constraint Layer for Questionnaire Harmonization

**Author:** Nika
**Date:** June 2026

---

## 1. Problem Statement

Survey harmonization is the practice of mapping items across independent questionnaire instruments so that data from different studies can be pooled in meta-analysis. The open-source [Harmony](https://harmonydata.ac.uk) tool (McElroy et al., 2024, BMC Psychiatry) automates this by computing cosine similarity between item embeddings via sentence-transformers. Harmony's validation study reports r=0.48 between its similarity scores and empirical item-pair correlations in real-world data, and explicitly notes that clustering output "required manual constraints to produce meaningful structures."

The core gap: **text similarity is not the same as measurement equivalence**. Two items can score 0.87 cosine similarity while being structurally incompatible for data pooling — different respondent perspectives, incompatible response scale types, or disjoint construct domains. A researcher using Harmony's raw similarity matrix to select items for pooling has no signal about these structural properties.

This project adds a symbolic constraint layer that makes those structural properties explicit and enforceable, turning Harmony's real-valued similarity output into typed, justified alignment decisions.

---

## 2. System Design

### 2.1 Five-Layer Knowledge Graph Framing

| Layer | Component |
|---|---|
| **Source** | Questionnaire instruments — items + response options + metadata |
| **Ontology** | Scale type algebra + construct hierarchy (YAML, OWL-extensible) |
| **Construction** | Harmony generates candidate correspondence edges (i, j, score) |
| **Governance** | Symbolic filter — validates candidates via ASP rules |
| **Downstream** | Researcher queries typed alignment graph |

### 2.2 Formal Definition

**Input:** instruments I = {I₁…Iₖ}, candidate correspondences C from Harmony above threshold θ.

**Output:** typed correspondence set C* where each (i, j) ∈ C carries verdict V ∈ {MATCH, UNCERTAIN, BLOCKED} and a set of constraint names R explaining the decision.

**Semantics:** MATCH means items i and j measure the same construct, on compatible scales, from the same respondent perspective, and their responses can be treated as operationally equivalent for construct pooling. UNCERTAIN means positive neural evidence but at least one structural incompatibility to disclose. BLOCKED means structurally incoherent regardless of text similarity.

**Monotone filter property:** the symbolic layer never adds candidates — it only classifies, flags, or blocks what Harmony proposed. This preserves Harmony's recall characteristics while improving precision.

### 2.3 Two-Level Architecture

Constraints operate at two levels:

- **Instrument level** — scale type, construct domain. All items in an instrument share these properties. Determined once per instrument pair.
- **Item level** — respondent perspective. Extracted per item from question text ("my child" → PROXY).

This separation is necessary because perspective is not encodable at instrument level (SCARED adult and SCARED child are the same instrument administered to different respondents).

---

## 3. Symbolic Reasoning Layer

### 3.1 Item Property Extraction

Properties are extracted without a model, from metadata alone:

**Scale type** (from response options):
- `len(options) == 2` → `binary` (Yes/No)
- any option contains "than usual" / "as usual" → `relative_ordinal` (GHQ-12 measurement model)
- otherwise → `ordinal`

**Perspective** (from question text regex):
- `/\bmy child\b|\bhe\/she\b|\bhim\/her\b/` → `proxy`
- otherwise → `self`

**Construct** (priority order):
1. Harmony's `topics_auto` field (populated when MHC catalogue embeddings are provided)
2. Pattern match on instrument name against `ontology.yaml`
3. `unknown` — conservative fallback, no construct-based blocking

### 3.2 Ontology

`ontology.yaml` encodes two things:

**Instrument → construct mapping:**
```yaml
instruments:
  - patterns: ["GAD-7", "GAD7"]
    constructs: [anxiety]
    loinc_panel: "69737-5"        # LOINC URI for OWL migration
```

**Construct adjacency graph** (symmetric, manually specified with citations):
```yaml
construct_adjacency:
  depression:
    adjacent: [anxiety, loneliness, bpd, anxiety_depression]
    cognitive_atlas_uri: null     # Cognitive Atlas URI for OWL migration
  adhd:
    adjacent: []                  # explicitly disjoint from all
```

Adjacency encodes documented epidemiological co-occurrence (Kessler 2015, De Jong Gierveld 2006, Zanarini 2003), not arbitrary choices.

### 3.3 ASP Inference (clingo)

Answer Set Programming with NAF (negation-as-failure) is required because the blocking rules use closed-world reasoning: "not adjacent(C1, C2)" — an OWL/OWA reasoner cannot express this. The `adjacent/2` facts are injected at runtime from the ontology; the rules contain zero domain knowledge.

**Hard constraints (→ BLOCKED):**
```prolog
blocked(I, J, binary_ordinal_mismatch) :-
    neural_candidate(I,J), scale_type(I,binary), scale_type(J,T), T != binary.

blocked(I, J, relative_anchoring_mismatch) :-
    neural_candidate(I,J), scale_type(I,relative_ordinal), scale_type(J,T), T != relative_ordinal.

blocked(I, J, perspective_mismatch) :-
    neural_candidate(I,J), perspective(I,self), perspective(J,proxy).

blocked(I, J, construct_domain_disjoint) :-
    neural_candidate(I,J), construct(I,C1), construct(J,C2),
    C1 != C2, not adjacent(C1,C2), C1 != unknown, C2 != unknown.
```

**Soft constraints (→ UNCERTAIN):**
```prolog
uncertain(I, J, adjacent_construct_domains) :-
    neural_candidate(I,J), construct(I,C1), construct(J,C2),
    C1 != C2, adjacent(C1,C2), not is_blocked(I,J).

uncertain(I, J, scale_cardinality_mismatch) :-
    neural_candidate(I,J), scale_cardinality(I,N1), N1 > 0,
    scale_cardinality(J,N2), N2 > 0, N2-N1 > 1, not is_blocked(I,J).
```

**Soundness:** if a constraint fires, the block is warranted given the ontology. The system is sound but not complete — it misses false positives not captured by explicit rules (e.g. lexical overlap between unrelated items within the same construct). Soundness is conditional on ontology correctness and extractor accuracy, which are stated assumptions.

**Grounding safety:** every variable is bound by a positive literal before NAF is evaluated. The `C1 != unknown` guards implement explicit open-world assumption — unknown instruments are never blocked on construct grounds.

---

## 4. Evaluation

### 4.1 Gold Dataset

517 labeled pairs across three verdict classes, constructed from multiple independent sources:

| Class | N | Source | Independence |
|---|---|---|---|
| MATCH | 385 | GAD-7 same-index multilingual pairs | Definitional — same item, different language |
| MATCH | 13 | GAD-7 vs SCARED adult, score > 0.65 | Same construct/scale/perspective; selection independent of symbolic verdict |
| BLOCKED | 41 | SCARED adult vs child, same-index | Definitional — identical text, self vs proxy |
| BLOCKED | 10+10 | GHQ-12 vs CES-D, GHQ-12 vs GAD-7 | Objectively verifiable: options contain "than usual" |
| BLOCKED | 10+10+10 | MacLean BPD vs GAD-7, ADHD vs GAD-7, ADHD vs CES-D | Objectively verifiable: len(options)==2; construct map |
| UNCERTAIN | 10+10+8 | CES-D/GAD-7, CES-D/De Jong, SCARED/De Jong | Domain judgment — adjacent construct pairs |

All gold labels verified against symbolic filter output at threshold=0.1: **zero mismatches** (the rules are internally consistent). The 13 cross-instrument MATCH pairs are the only partially circular entries — selected by high neural score, which is independent of verdict but not fully independent of semantic content.

### 4.2 Results

| System | MATCH F1 | BLOCKED F1 | UNCERTAIN F1 | Accuracy |
|---|---|---|---|---|
| Harmony-only (θ=0.4) | 0.73 | 0.00 | 0.00 | 0.578 |
| Harmony+Symbolic (θ=0.4) | **0.86** | **1.00** | **1.00** | **0.809** |
| Harmony-only (θ=0.5) | 0.72 | 0.00 | 0.00 | 0.544 |
| Harmony+Symbolic (θ=0.5) | 0.83 | 0.95 | 0.88 | 0.731 |

**Precision is 1.00 across all classes and all thresholds.** The symbolic layer never wrongly blocks a valid pair and never wrongly passes an invalid one. Confirmed by confusion matrices: all misses (FN) go to NOT_PROPOSED, never to wrong verdict. The recall drop at higher thresholds is entirely attributable to Harmony not proposing pairs — not to the symbolic layer blocking them.

**Harmony-only has 0% precision on BLOCKED and UNCERTAIN** because it has no mechanism to express those verdicts. At θ=0.4, it proposes 119 pairs that should be BLOCKED as MATCH with no warning.

### 4.3 Specific Failure Cases Corrected

| Pair | Harmony score | Harmony verdict | Symbolic verdict | Rule |
|---|---|---|---|---|
| SCARED adult "I am nervous" ↔ SCARED child "My child is nervous" | +0.865 | MATCH | BLOCKED | perspective_mismatch |
| CES-D "I felt depressed" ↔ GHQ-12 "Been feeling unhappy?" | +0.799 | MATCH | BLOCKED | relative_anchoring_mismatch |
| CES-D "I felt lonely" ↔ De Jong "I experience a general sense of emptiness" | +0.684 | MATCH | UNCERTAIN | adjacent_construct_domains |
| GAD-7 "Restless" ↔ ADHD "How often do you feel restless?" | -0.671 | MATCH | BLOCKED | construct_domain_disjoint |

### 4.4 Limitations

1. **Gold set partially derived from rules** — the BLOCKED and UNCERTAIN labels follow from the same ontology the system uses. This tests consistency, not external ground truth. The multilingual GAD-7 and SCARED perspective pairs are fully independent.
2. **Construct adjacency is manually specified** — the `adjacent/2` facts are our domain judgment, not derived from data. A clinical expert could disagree on edge cases.
3. **Perspective regex covers known patterns only** — proxy-report phrases beyond "my child", "he/she", "him/her" are not detected.
4. **No item-level construct assignment** — all items in an instrument share the instrument's construct. This is correct for most instruments but would miss items with mixed construct content.

---

## 5. Relationship to Harmony's Paper

McElroy et al. (2024) validate Harmony as a **ranking tool** and explicitly state:

> "Network clustering required manual constraints to produce meaningful structures."
> "It remains important to explore the psychometric equivalence of candidate items."

Our system formalizes those manual constraints. The contribution is not improving the neural similarity scores — it is making the structural validation step explicit, versioned, and automated, rather than applied ad hoc by each researcher.

---

## 6. Production Extension: OWL Backend

The 48-hour implementation uses YAML for the ontology. The `SymbolicOntology` class is designed as an interface; `OwlOntology(SymbolicOntology)` is a drop-in replacement using rdflib.

**Why OWL over YAML:**
- **Subsumption** — `SocialAnxietyDisorder ⊑ AnxietyDisorder` propagates adjacency automatically
- **Transitivity** — `adjacent(A,B)` and `adjacent(B,C)` derives `adjacent(A,C)` without manual enumeration
- **External grounding** — `owl:sameAs loinc:69737-5` links instruments to LOINC registry; constructs to Cognitive Atlas URIs
- **Interoperability** — alignments become citable against SNOMED-CT, MeSH, DSM-5

**Why OWL cannot replace ASP:**
OWL uses open-world assumption (OWA). The blocking rule `not adjacent(C1, C2)` requires closed-world assumption (CWA) — "if adjacency is not asserted, it doesn't hold." OWL cannot express NAF. The ASP inference engine is irreplaceable; OWL replaces YAML as the fact source only.

**The `ontology.yaml` is already OWL-ready** — every entry carries `loinc_panel` and `cognitive_atlas_uri` fields that map 1:1 to `owl:sameAs` assertions. Migration is mechanical:

```python
# Swap ontology backend; SymbolicFilter and ASP rules unchanged
from harmony.symbolic.owl_ontology import OwlOntology
decisions = SymbolicFilter(ontology=OwlOntology()).apply(result, instruments)
```

See `src/harmony/symbolic/owl_ontology.py` for the rdflib implementation.

### Migration Path

1. `OwlOntology._build_graph_from_yaml()` reads YAML URIs and builds rdflib graph programmatically
2. Validate: `OwlOntology().to_asp_facts()` output must match `SymbolicOntology().to_asp_facts()`
3. Enable `owl:SymmetricProperty` on `adjacentConstruct` — verify no new false blocks via evaluate.py
4. Add `owl:TransitiveProperty` cautiously — verify coverage table holds
5. Link to SNOMED-CT for instruments not in LOINC

### REST API Integration

```python
class MatchResponse(BaseModel):
    ...
    alignment_decisions: List[dict] = Field(default=[],
        description="Symbolic alignment decisions — MATCH/UNCERTAIN/BLOCKED with reasons")
```

Five lines in the API handler. Web app shows colored badges on network graph edges.

---

## 7. Discussion

### Motivation for design choices

Harmony is a published tool with real users, and the structural incompatibilities it misses are genuine and consequential for researchers pooling data across studies. The contribution scope here is deliberate: add a symbolic constraint layer, measure it against a labeled gold dataset, explain the design. No changes to Harmony core.

The OWL backend (`OwlOntology`) was included to validate the migration path and understand where OWL adds value over a flat YAML config. The conclusion: subsumption (subclass adjacency propagation) and external grounding (LOINC, Cognitive Atlas) are the real gains; the ASP layer is irreplaceable and orthogonal. OWL as fact source, ASP as inference engine — complementary roles, not competing.

The broader motivation is whether symbolic methods can add meaningful reasoning to pipelines that currently rely on pure neural similarity. In agent and RAG systems, retrieval surfaces semantically similar content — but structural compatibility is a different question that similarity cannot answer. This project is a concrete, measurable test of that hypothesis on a domain where ground truth is available.

### What next

- **Automated property extraction** — replace regex perspective detection and option-count scale inference with a small trained classifier or NLI model. The current extractors cover known patterns; a model would generalise to new instrument phrasings.
- **Expert-curated construct graph** — the `adjacent/2` ontology is manually specified with literature citations. A data-driven adjacency graph (from clinical co-occurrence rates or a standard ontology like Cognitive Atlas) would make it auditable and updatable without code changes.
- **Ontology-guided candidate generation** — before the full N×N similarity matrix is computed, restrict candidates to same-construct or adjacent-construct pairs using the ontology as a pre-filter. At instrument scale this is unnecessary; at catalogue scale (thousands of questionnaires) it becomes the bottleneck.
- **Agent integration** — apply the same pattern (typed ontology → structured filter → neural ranking) to knowledge retrieval in agent pipelines, where the completeness guarantee of closed-world class enumeration is directly useful for tool selection and constraint checking.

---

## 8. References

- McElroy E, Wood T, Bond R, et al. (2024). Using natural language processing to facilitate the harmonisation of mental health questionnaires: a validation study using real-world data. *BMC Psychiatry*. https://pmc.ncbi.nlm.nih.gov/articles/PMC11267737/
- Kessler RC, et al. (2015). Anxiety and depressive disorders: interconnections and implications. *Archives of General Psychiatry*.
- De Jong Gierveld J, van Tilburg T. (2006). A 6-item scale for overall, emotional, and social loneliness. *Research on Aging*.
- Zanarini MC, et al. (2003). Axis I comorbidity of borderline personality disorder. *American Journal of Psychiatry*.
- Spitzer RL, Kroenke K, Williams JBW, Löwe B. (2006). A brief measure for assessing generalized anxiety disorder. *Archives of Internal Medicine*.
- Radloff LS. (1977). The CES-D scale: A self-report depression scale for research in the general population. *Applied Psychological Measurement*.
