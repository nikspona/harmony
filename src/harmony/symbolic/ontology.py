from __future__ import annotations
from pathlib import Path
from typing import List, Optional

import yaml

DEFAULT_PATH = Path(__file__).parent / "ontology.yaml"


class SymbolicOntology:
    """
    Loads construct taxonomy from YAML. Authoritative source for:
    - instrument_name → constructs mapping (+ optional LOINC panel code)
    - construct adjacency graph → ASP adjacent/2 facts
    - construct → external URI (Cognitive Atlas / MeSH) for OWL migration

    Production migration: subclass as OwlOntology(SymbolicOntology), override
    constructs_for_instrument() and to_asp_facts() using rdflib. The loinc_panel
    and cognitive_atlas_uri YAML fields map 1:1 to OWL owl:sameAs assertions.
    """

    def __init__(self, path: Path | str | None = None):
        path = Path(path) if path else DEFAULT_PATH
        with open(path) as f:
            data = yaml.safe_load(f)

        self._patterns: list[tuple[list[str], list[str]]] = [
            (entry["patterns"], entry["constructs"])
            for entry in data.get("instruments", [])
        ]
        self._loinc: dict[str, str] = {
            p: entry["loinc_panel"]
            for entry in data.get("instruments", [])
            if "loinc_panel" in entry
            for p in entry["patterns"]
        }

        raw_adj = data.get("construct_adjacency", {})
        self._adjacency: dict[str, list[str]] = {
            c: (v["adjacent"] if isinstance(v, dict) else v)
            for c, v in raw_adj.items()
        }
        self._construct_uris: dict[str, Optional[str]] = {
            c: (v.get("cognitive_atlas_uri") if isinstance(v, dict) else None)
            for c, v in raw_adj.items()
        }

    def constructs_for_instrument(self, instrument_name: str) -> List[str]:
        name = instrument_name or ""
        for patterns, constructs in self._patterns:
            if any(p.lower() in name.lower() for p in patterns):
                return constructs
        return ["unknown"]

    def loinc_for_instrument(self, instrument_name: str) -> Optional[str]:
        name = instrument_name or ""
        for pattern, code in self._loinc.items():
            if pattern.lower() in name.lower():
                return code
        return None

    def uri_for_construct(self, construct: str) -> Optional[str]:
        return self._construct_uris.get(construct)

    def constructs_from_topics_auto(self, topics_auto: list | None) -> List[str]:
        if not topics_auto:
            return []
        known = set(self._adjacency.keys()) | {"unknown"}
        return [t for t in topics_auto if t in known] or []

    def infer_constructs(
        self,
        instrument_name: str,
        topics_auto: list | None = None,
    ) -> List[str]:
        """Priority: topics_auto (Harmony/MHC) > YAML pattern match > ['unknown']."""
        from_topics = self.constructs_from_topics_auto(topics_auto)
        if from_topics:
            return from_topics
        return self.constructs_for_instrument(instrument_name)

    def to_asp_facts(self) -> str:
        lines = []
        for construct, neighbors in self._adjacency.items():
            for neighbor in neighbors:
                lines.append(f"adjacent({construct}, {neighbor}).")
        return "\n".join(lines)
