"""
OwlOntology — production drop-in for SymbolicOntology backed by rdflib.

Builds an OWL graph from ontology.yaml (reading loinc_panel + cognitive_atlas_uri fields),
or loads an existing .owl/.ttl file. Exposes the same interface as SymbolicOntology so
SymbolicFilter and the ASP rules are completely unchanged.

Why OWL over YAML:
- Subsumption: SocialAnxietyDisorder ⊑ AnxietyDisorder propagates adjacency automatically
- Transitivity: adjacentConstruct as owl:TransitiveProperty derives indirect adjacency
- External grounding: owl:sameAs links to LOINC (instruments) and Cognitive Atlas (constructs)
- Interoperability: alignments become citable against SNOMED-CT, MeSH, DSM-5

Why OWL cannot replace ASP:
OWL uses open-world assumption (OWA). The rule `not adjacent(C1, C2)` requires closed-world
assumption (CWA). OWL replaces YAML as the fact *source* only; ASP remains the inference engine.

Usage:
    from harmony.symbolic.owl_ontology import OwlOntology
    from harmony.symbolic import SymbolicFilter

    # Drop-in replacement — everything else unchanged
    decisions = SymbolicFilter(ontology=OwlOntology()).apply(result, instruments)

    # Or load from an existing OWL/Turtle file
    decisions = SymbolicFilter(ontology=OwlOntology(owl_path="ontology.ttl")).apply(...)

Migration from YAML:
    1. Validate: OwlOntology().to_asp_facts() must match SymbolicOntology().to_asp_facts()
    2. Enable owl:SymmetricProperty on adjacentConstruct — re-run evaluate.py
    3. Optionally enable owl:TransitiveProperty — verify no false blocks introduced
    4. Populate cognitive_atlas_uri / loinc_panel in ontology.yaml for owl:sameAs grounding
"""
from __future__ import annotations
from pathlib import Path
from typing import List, Optional

from rdflib import Graph, Namespace, URIRef, Literal, RDF, OWL, RDFS
from rdflib.namespace import XSD

from .ontology import SymbolicOntology, DEFAULT_PATH

# Namespace for our measurement schema concepts
MSC = Namespace("http://example.org/measurement-schema-constraint#")
LOINC = Namespace("https://loinc.org/")
CATLAS = Namespace("https://www.cognitiveatlas.org/concept/id/")
SNOMED = Namespace("http://snomed.info/id/")


class OwlOntology(SymbolicOntology):
    """
    OWL-backed ontology using rdflib. Subclasses SymbolicOntology so it inherits
    the YAML loading and all accessor methods; overrides to_asp_facts() to query
    the RDF graph instead of the Python dict.

    If owl_path is given, loads from file. Otherwise builds graph from ontology.yaml
    (including loinc_panel and cognitive_atlas_uri fields).
    """

    def __init__(
        self,
        yaml_path: Path | str | None = None,
        owl_path: Path | str | None = None,
        symmetric: bool = True,
        transitive: bool = False,
    ):
        super().__init__(yaml_path)
        self._g = Graph()
        self._symmetric = symmetric
        self._transitive = transitive

        self._define_schema()

        if owl_path:
            self._g.parse(str(owl_path))
        else:
            self._build_graph_from_yaml()

        if symmetric:
            self._close_symmetry()
        if transitive:
            self._close_transitivity()

    def _define_schema(self):
        """Assert OWL schema — classes, properties, property characteristics."""
        g = self._g

        # Classes
        g.add((MSC.PsychologicalConstruct, RDF.type, OWL.Class))
        g.add((MSC.Instrument, RDF.type, OWL.Class))

        # adjacentConstruct property
        g.add((MSC.adjacentConstruct, RDF.type, OWL.ObjectProperty))
        g.add((MSC.adjacentConstruct, RDFS.domain, MSC.PsychologicalConstruct))
        g.add((MSC.adjacentConstruct, RDFS.range, MSC.PsychologicalConstruct))
        if self._symmetric:
            g.add((MSC.adjacentConstruct, RDF.type, OWL.SymmetricProperty))
        if self._transitive:
            g.add((MSC.adjacentConstruct, RDF.type, OWL.TransitiveProperty))

        # measuresConstruct property
        g.add((MSC.measuresConstruct, RDF.type, OWL.ObjectProperty))
        g.add((MSC.measuresConstruct, RDFS.domain, MSC.Instrument))
        g.add((MSC.measuresConstruct, RDFS.range, MSC.PsychologicalConstruct))

    def _build_graph_from_yaml(self):
        """
        Generate OWL triples from ontology.yaml — the mechanical migration step.
        Each YAML entry maps 1:1 to OWL assertions. loinc_panel → owl:sameAs loinc:CODE.
        cognitive_atlas_uri → owl:sameAs <uri>.
        """
        g = self._g

        # Construct individuals + adjacency + external URIs
        for construct, neighbors in self._adjacency.items():
            c_node = MSC[construct]
            g.add((c_node, RDF.type, MSC.PsychologicalConstruct))
            g.add((c_node, RDFS.label, Literal(construct, lang="en")))

            ext_uri = self._construct_uris.get(construct)
            if ext_uri:
                g.add((c_node, OWL.sameAs, URIRef(ext_uri)))

            for neighbor in neighbors:
                g.add((c_node, MSC.adjacentConstruct, MSC[neighbor]))

        # Instrument individuals + construct mappings + LOINC grounding
        for patterns, constructs in self._patterns:
            slug = patterns[0].replace("-", "_").replace(" ", "_")
            instr_node = MSC[slug]
            g.add((instr_node, RDF.type, MSC.Instrument))
            g.add((instr_node, RDFS.label, Literal(patterns[0], lang="en")))

            for c in constructs:
                g.add((instr_node, MSC.measuresConstruct, MSC[c]))

            loinc_code = self.loinc_for_instrument(patterns[0])
            if loinc_code:
                g.add((instr_node, OWL.sameAs, LOINC[loinc_code]))

    def _close_symmetry(self):
        """
        Materialise symmetric closure: if adjacent(A,B) assert adjacent(B,A).
        rdflib does not apply OWL semantics automatically — we do it manually.
        In production, use owlready2 or HermiT for full OWL reasoning.
        """
        g = self._g
        to_add = []
        for s, _, o in g.triples((None, MSC.adjacentConstruct, None)):
            to_add.append((o, MSC.adjacentConstruct, s))
        for triple in to_add:
            g.add(triple)

    def _close_transitivity(self):
        """
        Materialise transitive closure: if adjacent(A,B) and adjacent(B,C) assert adjacent(A,C).
        Runs until fixed point. Use cautiously — may derive unexpected adjacencies.
        """
        g = self._g
        changed = True
        while changed:
            changed = False
            to_add = []
            for a, _, b in g.triples((None, MSC.adjacentConstruct, None)):
                for _, _, c in g.triples((b, MSC.adjacentConstruct, None)):
                    if not (a, MSC.adjacentConstruct, c) in g:
                        to_add.append((a, MSC.adjacentConstruct, c))
            for triple in to_add:
                g.add(triple)
                changed = True

    def to_asp_facts(self) -> str:
        """
        Query adjacentConstruct from OWL graph — same output format as YAML version.
        After symmetry/transitivity closure, may return more facts than the YAML version.
        """
        lines = set()
        for s, _, o in self._g.triples((None, MSC.adjacentConstruct, None)):
            c1 = str(s).split("#")[-1]
            c2 = str(o).split("#")[-1]
            lines.add(f"adjacent({c1}, {c2}).")
        return "\n".join(sorted(lines))

    def save_turtle(self, path: Path | str):
        """Serialize the OWL graph to Turtle format for inspection or reuse."""
        self._g.serialize(destination=str(path), format="turtle")

    def describe(self) -> dict:
        """Summary of what's in the graph — useful for debugging."""
        constructs = list(self._g.subjects(RDF.type, MSC.PsychologicalConstruct))
        instruments = list(self._g.subjects(RDF.type, MSC.Instrument))
        adjacencies = list(self._g.triples((None, MSC.adjacentConstruct, None)))
        same_as = list(self._g.triples((None, OWL.sameAs, None)))
        return {
            "constructs": len(constructs),
            "instruments": len(instruments),
            "adjacency_triples": len(adjacencies),
            "same_as_links": len(same_as),
            "symmetric": self._symmetric,
            "transitive": self._transitive,
        }
