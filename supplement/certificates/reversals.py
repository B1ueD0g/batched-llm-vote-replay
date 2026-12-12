"""Post hoc minimal rollback witnesses for a strict voter (Python 3.12)."""
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
from hashlib import sha256
import argparse
import json

HERE = Path(__file__).resolve().parent
SOURCE = "fead377599181c41453bc3a43cea430417eb677031e68d8b08ac21e67061eedc"


def powerset(indices):
    for size in range(len(indices) + 1):
        yield from map(frozenset, combinations(indices, size))


def vote(labels, t):
    if None in labels:
        return None
    for label in labels:
        if labels.count(label) >= t:
            return label
    return None


def witnesses(x, z, t):
    """Inclusion-minimal index sets whose rollback from z to x changes the action."""
    assert len(x) == len(z) and len(z)//2 < t <= len(z)
    changed = [j for j in range(len(z)) if x[j] != z[j]]
    counts = Counter(z)
    winner = next((v for v, c in counts.items() if c >= t), None)
    if None not in counts and winner is not None:
        fail = {frozenset([j]) for j in changed if x[j] is None}
        lost = [j for j in changed if z[j] == winner and x[j] is not None]
        return fail.union(map(frozenset, combinations(lost, counts[winner]-t+1)))
    missing = frozenset(j for j, b in enumerate(z) if b is None)
    if any(x[j] is None for j in missing):
        return set()
    counts.pop(None, None)
    counts.update(x[j] for j in missing)
    options = defaultdict(list)
    for j in changed:
        if j not in missing and x[j] is not None:
            options[x[j]].append(j)
    candidates = set()
    for a in counts.keys() | options.keys():
        need = max(0, t - counts[a])
        for s in combinations(options[a], need):
            candidates.add(missing.union(s))
    return {s for s in candidates if not any(b < s for b in candidates)}


def checked(x, z, t):
    """Independent enumeration verifies the family and every possible pin set."""
    family = witnesses(x, z, t)
    diff = [j for j in range(len(z)) if x[j] != z[j]]
    original = vote(z, t)
    all_sets = list(powerset(diff))
    observed = {s for s in all_sets
                if vote([x[j] if j in s else z[j] for j in range(len(x))], t) != original}
    assert family == {s for s in observed if not any(b < s for b in observed)}
    assert all(len(s) > 0 for s in family)
    min_pins = None
    for p in all_sets:
        hits = all(p & s for s in family)
        sufficient = not any(p.isdisjoint(s) for s in observed)
        assert hits == sufficient
        if hits and min_pins is None:
            min_pins = len(p)
    assert min_pins is not None
    return family, min_pins


def display(family):
    return sorted(([j+1 for j in sorted(s)] for s in family), key=lambda x: (len(x), x))


def histogram(values):
    return {str(n): v for n, v in sorted(Counter(values).items())}


def physical(rows, reverse):
    counts = Counter()
    examples = defaultdict(list)
    distributions = defaultdict(list)
    for r in rows:
        x, z, gold = r["x"], r["z"], r["gold"]
        assert len(x) == len(z) == 5 and gold is not None
        assert vote(x, 3) == r["before"]["answer"] and vote(z, 3) == r["after"]["answer"]
        if reverse:
            x, z = z, x
        a, b = vote(x, 3), vote(z, 3)
        changed = a != b
        assert changed == r["decision_changed"]
        new_wrong = (a is None or a == gold) and b is not None and b != gold
        bit_diff = (a == gold) != (b == gold)
        family, minimum = checked(x, z, 3)
        one = any(len(s) == 1 for s in family)
        counts["total_pins"] += minimum
        counts["total_witnesses"] += len(family)
        counts["any_witness"] += bool(family)
        counts["any_singleton"] += one
        counts["changed"] += changed
        counts["changed_singleton"] += changed and one
        counts["changed_no_singleton"] += changed and not one
        counts["changed_hidden_by_correctness"] += changed and not bit_diff
        counts["changed_visible_by_correctness"] += changed and bit_diff
        counts["new_wrong"] += new_wrong
        counts["new_wrong_singleton"] += new_wrong and one
        counts["new_wrong_no_singleton"] += new_wrong and not one
        counts["new_wrong_hidden_by_correctness"] += new_wrong and not bit_diff
        counts["new_wrong_visible_by_correctness"] += new_wrong and bit_diff
        counts["equal_endpoints_with_witness"] += not changed and bool(family)
        distributions["family_size_all"].append(len(family))
        distributions["witness_sizes_all"].extend(map(len, family))
        if changed:
            distributions["family_size_changed"].append(len(family))
            distributions["minimum_rollback_size_changed"].append(min(map(len, family)))
        if new_wrong:
            distributions["family_size_new_wrong"].append(len(family))
            distributions["minimum_rollback_size_new_wrong"].append(min(map(len, family)))
        if family:
            example = dict(question=r["question"], arm=r["arm"], batch=r["batch"],
                           gold=gold, x=x, z=z, x_decision=a, z_decision=b,
                           minimal_sets_one_based=display(family), minimum_pins=minimum)
            cat = ("new_wrong" if new_wrong else
                   "other_changes" if changed else "equal_endpoints")
            examples[cat].append(example)
    assert counts["total_pins"] == (37 if reverse else 42)
    return dict(pairs=len(rows), counts=dict(counts), cases=examples,
                histograms={k: histogram(v) for k, v in distributions.items()})


def study(source):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("Unexpected 1.0.0 paired-record digest")
    rows = [json.loads(row) for row in raw.splitlines()]
    pairs = [r for r in rows if r["cohort"] == "jss_apc_off_reset"]
    assert len(pairs) == 500
    report = dict(input_sha256=SOURCE, off_to_reset=physical(pairs, False),
                  reset_to_off=physical(pairs, True))
    checks = Counter()
    for k in range(2, 6):
        for seq in product((None, "A", "B"), repeat=2*k):
            for t in range(k//2+1, k+1):
                checked(seq[:k], seq[k:], t)
                checks[str(k)] += 1
    assert sum(checks.values()) == 191808
    report["exhaustive_pairs_and_thresholds_by_width"] = dict(checks)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pairs", type=Path, default=HERE.parent/"data/metal/results/pairs.jsonl")
    cli.add_argument("--print", action="store_true", dest="display")
    args = cli.parse_args()
    if not __debug__:
        cli.error("Assertions must be enabled")
    result = study(args.pairs)
    if args.display:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        assert result == json.loads((HERE/"reversals.json").read_text())
        print("All rollback witnesses and hitting-set checks passed.")
