"""
Evaluate Harmony-only vs Harmony+Symbolic against test_dataset.json.

Harmony-only baseline: any pair above threshold → MATCH (no blocking, no flagging).
Harmony+Symbolic: uses SymbolicFilter verdicts.

Reports per-class P/R/F1, overall accuracy, and a confusion matrix for each threshold.
Pairs not proposed by Harmony (below threshold) are tracked separately from wrong decisions.
"""
import json
import os
from pathlib import Path
os.environ["HARMONY_NO_PARSING"] = "1"

from harmony.examples import example_instruments
from harmony.matching.default_matcher import match_instruments
from harmony.symbolic import SymbolicFilter, Verdict
from collections import defaultdict, Counter

THRESHOLDS = [0.4, 0.5, 0.6, 0.7]
DATASET_PATH = Path(__file__).parent / "test_dataset.json"
VERDICTS = ["MATCH", "UNCERTAIN", "BLOCKED"]


def load_dataset():
    with open(DATASET_PATH) as f:
        return json.load(f)


def pair_key(inst1, text1, inst2, text2):
    a = (inst1.strip(), text1.strip())
    b = (inst2.strip(), text2.strip())
    return (min(a, b), max(a, b))


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def evaluate_system(dataset, lookup, system_name):
    """
    lookup: {pair_key → verdict_str} or None (Harmony-only baseline).
    For Harmony-only: every key in lookup is MATCH; anything absent = not proposed.
    """
    conf = defaultdict(Counter)  # conf[expected_v][pred_v] = count
    not_proposed = 0

    for e in dataset:
        k = pair_key(e["q1_instrument"], e["q1_text"],
                     e["q2_instrument"], e["q2_text"])
        expected_v = e["expected_verdict"]
        pred_v = lookup.get(k)

        if pred_v is None:
            not_proposed += 1
            conf[expected_v]["NOT_PROPOSED"] += 1
        else:
            conf[expected_v][pred_v] += 1

    total = len(dataset)
    correct = sum(conf[v][v] for v in VERDICTS)

    return conf, correct / total if total else 0, not_proposed


def print_results(label, conf, acc, not_proposed, total):
    print(f"\n  [{label}]  accuracy={acc:.3f}  not_proposed={not_proposed}/{total}")
    print(f"  {'Class':10} {'P':>6} {'R':>6} {'F1':>6}  {'TP':>4} {'FP':>4} {'FN':>4}")
    print(f"  {'-'*46}")
    for v in VERDICTS:
        tp = conf[v][v]
        fp = sum(conf[g][v] for g in VERDICTS if g != v)
        fn = sum(conf[v][p] for p in list(VERDICTS) + ["NOT_PROPOSED"] if p != v)
        p, r, f = prf(tp, fp, fn)
        print(f"  {v:10} {p:6.2f} {r:6.2f} {f:6.2f}  {tp:4} {fp:4} {fn:4}")


def print_confusion(label, conf):
    pred_labels = VERDICTS + ["NOT_PROPOSED"]
    print(f"\n  Confusion matrix [{label}]  (rows=dataset, cols=predicted)")
    header = f"  {'':12}" + "".join(f"{p:>14}" for p in pred_labels)
    print(header)
    for g in VERDICTS:
        row = f"  {g:12}" + "".join(f"{conf[g][p]:>14}" for p in pred_labels)
        print(row)


def main():
    dataset = load_dataset()
    total = len(dataset)
    counts = Counter(e["expected_verdict"] for e in dataset)
    print(f"Gold dataset: {total} pairs")
    for v, n in counts.most_common():
        print(f"  {v:10}: {n}")

    # Load all needed instruments
    needed = set()
    for e in dataset:
        needed.add(e["q1_instrument"])
        needed.add(e["q2_instrument"])
    instruments = [i for i in example_instruments.values() if i.instrument_name in needed]
    print(f"\nLoaded {len(instruments)} instruments — running Harmony...")
    result = match_instruments(instruments)
    questions = result.questions
    matrix = result.similarity_with_polarity
    id_to_name = {i.instrument_id: i.instrument_name for i in instruments}

    print("="*72)
    for threshold in THRESHOLDS:
        print(f"\nThreshold θ = {threshold}")

        # Harmony-only baseline: proposed pairs → MATCH, rest → NOT_PROPOSED
        harmony_lookup = {}
        for i, qi in enumerate(questions):
            for j, qj in enumerate(questions):
                if j <= i or qi.instrument_id == qj.instrument_id:
                    continue
                if abs(matrix[i, j]) >= threshold:
                    k = pair_key(id_to_name.get(qi.instrument_id, ""),
                                 qi.question_text,
                                 id_to_name.get(qj.instrument_id, ""),
                                 qj.question_text)
                    harmony_lookup[k] = "MATCH"

        # Symbolic
        sf = SymbolicFilter()
        decisions = sf.apply(result, instruments, threshold=threshold)
        symbolic_lookup = {}
        for d in decisions:
            k = pair_key(d.q1_instrument, d.q1_text, d.q2_instrument, d.q2_text)
            symbolic_lookup[k] = d.verdict.value

        h_conf, h_acc, h_np = evaluate_system(dataset, harmony_lookup, "Harmony-only")
        s_conf, s_acc, s_np = evaluate_system(dataset, symbolic_lookup, "Symbolic")

        print_results("Harmony-only", h_conf, h_acc, h_np, total)
        print_results("Harmony+Symbolic", s_conf, s_acc, s_np, total)
        print_confusion("Harmony-only", h_conf)
        print_confusion("Harmony+Symbolic", s_conf)
        print("-"*72)

    print("\nKey metrics:")
    print("  P=1.00 on BLOCKED means no valid pair was ever wrongly blocked.")
    print("  R on MATCH shows coverage — drops at high θ due to Harmony not proposing pairs.")
    print("  NOT_PROPOSED pairs below threshold are Harmony's recall limit, not symbolic errors.")


if __name__ == "__main__":
    main()
