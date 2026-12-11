"""Exercise the two algorithms in the draft without model calls."""

from itertools import combinations, permutations, product
from collections import Counter
from pathlib import Path
import json
import argparse


def minimum(x, z, t):
    """Algorithm 2. Direct scans keep the oracle easy to inspect, without indexed labels."""
    domains = [set(pair) for pair in zip(x, z)]
    required = {j for j, B in enumerate(domains) if None in B}
    v = vote(z, t)
    if v is not None:
        forced = sum(B == {v} or (j in required and z[j] == v) for j, B in enumerate(domains))
        possible = [
            j for j, B in enumerate(domains) if j not in required and len(B) > 1 and z[j] == v
        ]
        return required.union(possible[: max(0, t - forced)])
    if any(B == {None} for B in domains):
        return set()
    invalid = {z.index(None)} if None in z else None
    need = set()
    for a in set.union(*domains) - {None}:
        e = max(0, sum(a in B for B in domains) - t + 1)
        options = [i for i in range(len(z)) if x[i] == a and z[i] not in (None, a)]
        if len(options) < e:
            assert invalid
            return invalid
        need.update(options[:e])
    return need if invalid is None else min([invalid, need], key=len)


def vote(z, t):
    if None in z:
        return None
    return next((a for a, num in Counter(z).items() if num >= t), None)


def pin_domain(x, z, t):
    # Every assignment that would break the decision must conflict with at least one pin.
    diffs = [j for j in range(len(z)) if x[j] != z[j]]
    target = vote(z, t)
    bad = [
        {i for i in diffs if m[i] != z[i]}
        for m in product(*map(set, zip(x, z)))
        if vote(m, t) != target
    ]
    return diffs, bad


def check_pins(x, z, t):
    chosen = minimum(x, z, t)
    diffs, bad = pin_domain(x, z, t)
    assert all(m & chosen for m in bad)
    for n in range(len(chosen)):
        assert not any(all(m.intersection(pins) for m in bad) for pins in combinations(diffs, n))
    return len(chosen)


def greedy_delete(order, bad):
    """Delete a pin exactly when the remaining pins still rule out every bad vector."""
    pins = set(order)
    for i in order:
        proposal = pins - {i}
        if all(proposal & conflict for conflict in bad):
            pins = proposal
    assert all(pins & conflict for conflict in bad)
    return frozenset(pins)


def check_tight_examples():
    """A fixed first deletion can cost k-1 pins when a single invalid label suffices."""
    for k in range(3, 12, 2):
        half = k // 2
        x = (3,) + (1,) * half + (2,) * half
        z = (None,) + (2,) * half + (1,) * half
        t = half + 1
        diffs, bad = pin_domain(x, z, t)
        assert vote(x, t) is None and vote(z, t) is None
        assert minimum(x, z, t) == {0} and check_pins(x, z, t) == 1
        assert greedy_delete(diffs, bad) == set(range(1, k))
        # The bound concerns fixed orders. Delaying the invalid position avoids this gap.
        assert greedy_delete(diffs[1:] + diffs[:1], bad) == {0}
    print("Odd-width examples k=3,5,7,9,11: first-invalid deletion k-1, exact minimum 1")


def check_orders(x, z, t, optimum):
    """Post hoc sensitivity. Equal slots need no pin; d=0 has one empty order."""
    diffs, bad = pin_domain(x, z, t)
    sets = Counter(greedy_delete(order, bad) for order in permutations(diffs))
    assert all(len(pins) == optimum for pins in sets)
    return sum(sets.values()), len(sets)


def check_routing(m, k):
    """Track tape identities, not numeric seed equality or measured independence."""
    calls = max(m, k)
    donors = []
    for d in range(calls):
        row = []
        for j in range(k):
            r = (d - j) % calls
            # Empty cells get distinct fresh stream identities, outside the anchor set.
            row.append((r, j) if r < m else (m + d, j))
        anchors = [r for r, _ in row if r < m]
        assert len(set(anchors)) == len(anchors) == min(m, k)
        donors.append(row)
    assert len(set().union(*map(set, donors))) == calls * k
    for j in range(k):
        sources = [row[j][0] for row in donors if row[j][0] < m]
        assert sorted(sources) == list(range(m))
    for r in range(m):
        selected = [donors[(r + j) % calls] for j in range(k)]
        assert [values[j] for j, values in enumerate(selected)] == [(r, j) for j in range(k)]
        assert all(sum(t[0] == r for t in row) == 1 for row in selected)
        assert len(set().union(*map(set, selected))) == k * k


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "archive",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[1] / "data",
    )
    if not __debug__:
        cli.error("Run without -O to enable assertions")
    archive = cli.parse_args().archive
    for k in range(2, 12):
        for m in range(1, 12):
            check_routing(m, k)
    check_tight_examples()
    examples = 0
    for k in range(2, 6):
        for xz in product((None, "A", "B"), repeat=2 * k):
            for t in range(k // 2 + 1, k + 1):
                check_pins(xz[:k], xz[k:], t)
                examples += 1
    sums = [0, 0]
    orders = [0, 0]
    solutions = [Counter(), Counter()]
    rows = [
        json.loads(b)
        for b in (archive / "metal/results/pairs.jsonl").read_bytes().splitlines()
    ]
    for r in rows:
        x, z = r["x"], r["z"]
        for i, (a, b) in enumerate(((x, z), (z, x))):
            sz = check_pins(a, b, 3)
            if r["cohort"] == "jss_apc_off_reset":
                sums[i] += sz
                count, distinct = check_orders(a, b, 3, sz)
                orders[i] += count
                solutions[i][distinct] += 1
    assert examples == 191808 and len(rows) == 1600
    assert sums == [42, 37]
    assert orders == [756, 756]
    assert solutions == [{1: 498, 2: 2}, {1: 494, 2: 4, 3: 2}]
    print("500 APC pairs, forward/reverse orders with minimum size:", orders)
    print("Distinct greedy pin sets per pair (number of sets -> pairs):", *solutions)
    print(
        "Validated cyclic assignments m=1..11, k=2..11 and pin soundness + minimality for",
        examples,
        "small-domain triples (x,z,t) and",
        2 * len(rows),
        "directions on captured records",
    )


if __name__ == "__main__":
    main()
