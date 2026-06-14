from pathlib import Path
from typing import List, Optional

import yaml

DEFAULT_PATH = Path(__file__).parent / "ontology.yaml"


class SymbolicOntology:
    """
    Loads construct taxonomy from constructs.yaml. Authoritative source for:
    - instrument_name → constructs mapping
    - construct adjacency graph → ASP adjacent/2 facts
    - construct → external URI (Cognitive Atlas / MeSH) for future ontology integration
    """

    def __init__(self, path: Path | str | None = None):
        """Load ontology from YAML. Defaults to constructs.yaml next to this file."""
        path = Path(path) if path else DEFAULT_PATH
        with open(path) as f:
            data = yaml.safe_load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Ontology file is empty or malformed: {path}")

        self._patterns: list[tuple[list[str], list[str]]] = [
            (entry["patterns"], entry["constructs"])
            for entry in data.get("instruments", [])
        ]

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
        """Return construct labels for an instrument by matching its name against YAML patterns.

        Falls back to ['unknown'] if no pattern matches — unknown instruments are never
        blocked on construct grounds by the ASP rules.
        """
        name = instrument_name or ""
        for patterns, constructs in self._patterns:
            if any(p.lower() in name.lower() for p in patterns):
                return constructs
        return ["unknown"]

    def uri_for_construct(self, construct: str) -> Optional[str]:
        """Return the Cognitive Atlas URI for a construct, or None if not mapped."""
        return self._construct_uris.get(construct)

    def constructs_from_topics_auto(self, topics_auto: list | None) -> List[str]:
        """Filter Harmony's MHC-derived topics_auto list to known constructs only.

        Returns empty list if topics_auto is absent or contains no known constructs,
        triggering fallback to instrument-name pattern matching in infer_constructs().
        """
        if not topics_auto:
            return []
        known = set(self._adjacency.keys()) | {"unknown"}
        return [t for t in topics_auto if t in known] or []

    def infer_constructs(
        self,
        instrument_name: str,
        topics_auto: list | None = None,
    ) -> List[str]:
        """Resolve construct labels for an instrument item.

        Priority: topics_auto (Harmony/MHC catalogue) > YAML pattern match > ['unknown'].
        """
        from_topics = self.constructs_from_topics_auto(topics_auto)
        if from_topics:
            return from_topics
        return self.constructs_for_instrument(instrument_name)

    def to_asp_facts(self) -> str:
        """Emit adjacent/2 ASP facts for all construct pairs in the adjacency graph."""
        lines = []
        for construct, neighbors in self._adjacency.items():
            for neighbor in neighbors:
                lines.append(f"adjacent({construct}, {neighbor}).")
        return "\n".join(lines)
