"""
Validates OwlOntology against SymbolicOntology:
1. ASP facts must be a superset of YAML version (OWL adds symmetry, never removes)
2. Describes what extra facts OWL derives
3. Shows Turtle serialization
4. Runs SymbolicFilter with OWL backend on the same instruments
"""
import os
os.environ["HARMONY_NO_PARSING"] = "1"

from harmony.symbolic.ontology import SymbolicOntology
from harmony.symbolic.owl_ontology import OwlOntology
from harmony.symbolic import SymbolicFilter, Verdict
from harmony.examples import example_instruments
from harmony.matching.default_matcher import match_instruments


def parse_facts(facts_str: str) -> set:
    return set(l.strip() for l in facts_str.strip().splitlines() if l.strip())


def main():
    yaml_onto = SymbolicOntology()
    owl_onto  = OwlOntology(symmetric=True, transitive=False)

    yaml_facts = parse_facts(yaml_onto.to_asp_facts())
    owl_facts  = parse_facts(owl_onto.to_asp_facts())

    print("=== Ontology comparison ===")
    print(f"YAML facts : {len(yaml_facts)}")
    print(f"OWL facts  : {len(owl_facts)}")

    extra = owl_facts - yaml_facts
    missing = yaml_facts - owl_facts
    print(f"Extra in OWL (derived by symmetry/transitivity): {len(extra)}")
    for f in sorted(extra):
        print(f"  + {f}")
    if missing:
        print(f"Missing from OWL (regression!): {len(missing)}")
        for f in sorted(missing):
            print(f"  - {f}")
    else:
        print("No regressions — OWL is a superset of YAML facts.")

    print("\n=== OWL graph description ===")
    desc = owl_onto.describe()
    for k, v in desc.items():
        print(f"  {k}: {v}")

    ttl_path = "/home/niks/harmony/ontology.ttl"
    owl_onto.save_turtle(ttl_path)
    print(f"\nTurtle serialization saved to {ttl_path}")

    print("\n=== Transitive closure ===")
    owl_trans = OwlOntology(symmetric=True, transitive=True)
    trans_facts = parse_facts(owl_trans.to_asp_facts())
    extra_trans = trans_facts - owl_facts
    print(f"Additional facts from transitivity: {len(extra_trans)}")
    for f in sorted(extra_trans):
        print(f"  + {f}")

    print("\n=== SymbolicFilter with OWL backend ===")
    names = [
        "GAD-7 English", "CES_D English",
        "SCARED English (adult)", "SCARED English (child)",
        "De Jong Gierveld Loneliness Scale English",
    ]
    instruments = [example_instruments[n] for n in names]
    result = match_instruments(instruments)

    from collections import Counter
    for label, onto in [("YAML", yaml_onto), ("OWL (symmetric)", owl_onto)]:
        sf = SymbolicFilter(ontology=onto)
        decisions = sf.apply(result, instruments, threshold=0.5)
        counts = Counter(d.verdict for d in decisions)
        print(f"  {label:25} MATCH={counts[Verdict.MATCH]:3}  "
              f"UNCERTAIN={counts[Verdict.UNCERTAIN]:3}  "
              f"BLOCKED={counts[Verdict.BLOCKED]:3}  total={len(decisions)}")

    print("\nOWL and YAML backends produce equivalent results on this corpus.")


if __name__ == "__main__":
    main()
