"""Strict-voter pin counts, ordering effects and synthetic width checks (Python 3.12)."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, permutations, product
import argparse
import json
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
SOURCE = "fead377599181c41453bc3a43cea430417eb677031e68d8b08ac21e67061eedc"
WIDTHS = (5, 9, 15, 21, 31)
SEED = 243114


def strict(z, t):
    """None represents either failure to parse or abstention, according to context."""
    if None in z:
        return None
    return next((v for v, n in Counter(z).items() if n >= t), None)


def minimum(x, z, t):
    """Direct indexed implementation of Algorithm 2. Return a set of positions."""
    winner = strict(z, t)
    if winner is not None:
        pins, extra, forced = set(), [], 0
        for j, (a, b) in enumerate(zip(x, z)):
            if a is None:
                pins.add(j)
            if b == winner:
                if a in (None, b):
                    forced += 1
                else:
                    extra.append(j)
        return pins.union(extra[:max(0, t - forced)])
    invalid = None
    counts, eligible = Counter(), defaultdict(list)
    for j, (a, b) in enumerate(zip(x, z)):
        if a is b is None:
            return set()
        if b is None:
            invalid = j
        else:
            counts[b] += 1
        if a is not None and a != b:
            counts[a] += 1
            if b is not None:
                eligible[a].append(j)
    pins = set()
    for a, count in counts.items():
        need = max(0, count - t + 1)
        if need > len(eligible[a]):
            assert invalid is not None
            return {invalid}
        pins.update(eligible[a][:need])
    return {invalid} if invalid is not None and len(pins) > 1 else pins


def deletion(x, z, t, order):
    """Incremental sufficiency tests, one constant-size update per attempted deletion."""
    pins = set(order)
    winner = strict(z, t)
    if winner is not None:
        forced = z.count(winner)
        for j in order:
            # The current box permits no invalid completion. Restoring None breaks it.
            if x[j] is not None and forced - (z[j] == winner) >= t:
                pins.remove(j)
                forced -= z[j] == winner
        return pins
    # Initially every domain is a singleton. Count only valid support for release.
    capacity = Counter(z)
    fixed_invalid = capacity.pop(None, 0)
    threats = sum(n >= t for n in capacity.values())
    for j in order:
        a = x[j]
        new_threat = a is not None and capacity[a] == t - 1
        if fixed_invalid - (z[j] is None) > 0 or threats + new_threat == 0:
            pins.remove(j)
            fixed_invalid -= z[j] is None
            threats += new_threat
            if a is not None:
                capacity[a] += 1
    return pins


def predict(x, z, t, order):
    """Predict the final size directly from the suffix after the last invalid pin."""
    if None not in z:
        return len(minimum(x, z, t))
    if any(a is b is None for a, b in zip(x, z)):
        return 0
    last = max(i for i, j in enumerate(order) if z[j] is None)
    available = Counter(x[j] for j in order[last+1:] if x[j] is not None)
    counts = Counter(v for pair in zip(x, z) for v in set(pair) if v is not None)
    need = {v: n - t + 1 for v, n in counts.items() if n >= t}
    return sum(need.values()) if all(available[v] >= need[v] for v in need) else 1


def oracle(x, z, t, order):
    """Independent search over all mixtures and pin sets. No support-count shortcut."""
    def vote(seq):
        if None not in seq:
            for a in seq:
                if seq.count(a) >= t:
                    return a
        return None

    bad = []
    target = vote(z)
    for bits in product((False, True), repeat=len(order)):
        changed = {j for j, b in zip(order, bits) if b}
        seq = [a if j in changed else z[j] for j, a in enumerate(x)]
        if vote(seq) != target:
            bad.append(changed)
    for n in range(len(order) + 1):
        if any(all(c.intersection(pins) for c in bad)
               for pins in combinations(order, n)):
            return n, bad
    raise AssertionError("Full pin set must work")


def sufficient(x, z, t, pins):
    """Independent domain scan for widths too large for full enumeration."""
    box = [{b} if j in pins else {a, b} for j, (a, b) in enumerate(zip(x, z))]
    y = strict(z, t)
    if y is not None:
        return all(None not in B for B in box) and box.count({y}) >= t
    return {None} in box or all(sum(a in B for B in box) < t
                               for a in set(x).union(z) if a is not None)


def check(x, z, t, exhaustive=False, all_orders=False):
    assert len(x) == len(z) and len(x) // 2 < t <= len(x)
    diff = [j for j in range(len(x)) if x[j] != z[j]]
    delayed = [j for j in diff if z[j] is not None] + [j for j in diff if z[j] is None]
    direct = minimum(x, z, t)
    plain = deletion(x, z, t, diff)
    last = deletion(x, z, t, delayed)
    assert len(plain) == predict(x, z, t, diff) >= len(direct) == len(last)
    groups = (direct, plain, last)
    if exhaustive:
        size, bad = oracle(x, z, t, diff)
        assert len(direct) == size
        assert all(c & P for P in groups for c in bad)
        assert all(P.issubset(diff) for P in groups)
    else:
        assert all(sufficient(x, z, t, P) for P in groups)
    trials = suboptimal = 0
    if all_orders:
        assert exhaustive
        for order in permutations(diff):
            P = deletion(x, z, t, order)
            assert all(c & P for c in bad)
            assert len(P) == predict(x, z, t, order)
            trials += 1
            suboptimal += len(P) > size
    return len(diff), len(direct), len(plain), len(last), trials, suboptimal


def summarize(rows):
    n = len(rows)
    hist = Counter(a[0] for a in rows)
    return dict(cases=n, distance={str(d): hist[d] for d in sorted(hist)},
                endpoint_box_vectors=sum(2 ** a[0] for a in rows),
                largest_box=2 ** max(hist), deletion_probes_per_method=sum(a[0] for a in rows),
                direct_pins=sum(a[1] for a in rows), natural_pins=sum(a[2] for a in rows),
                invalid_last_pins=sum(a[3] for a in rows),
                natural_above_minimum=sum(a[2] > a[1] for a in rows),
                largest_natural_excess=max(a[2] - a[1] for a in rows),
                invalid_last_above_minimum=sum(a[3] > a[1] for a in rows),
                permutations_checked=sum(a[4] for a in rows),
                permutations_above_minimum=sum(a[5] for a in rows))


def study(source):
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raise ValueError("Unexpected 1.0.0 paired-record digest")
    records = [json.loads(line) for line in raw.splitlines()]
    pairs = [(r["x"], r["z"]) for r in records if r["cohort"] == "jss_apc_off_reset"]
    assert len(pairs) == 500
    out = dict(input_sha256=SOURCE, seed=SEED, small={}, physical={}, synthetic={}, stress={})
    for name, seq in (("off_to_reset", pairs), ("reset_to_off", [(z, x) for x, z in pairs])):
        out["physical"][name] = summarize([check(x, z, 3, True, True) for x, z in seq])
    for k in range(2, 6):
        rows = [check(seq[:k], seq[k:], t, True, k <= 4)
                for seq in product((None, "A", "B"), repeat=2*k)
                for t in range(k//2+1, k+1)]
        out["small"][str(k)] = summarize(rows)
    for k in WIDTHS:
        h = k//2
        x = ("C",) + ("A",)*h + ("B",)*h
        z = (None,) + ("B",)*h + ("A",)*h
        row = check(x, z, h+1, k <= 9)
        assert row[:4] == (k, 1, k-1, 1)
        out["stress"][str(k)] = summarize([row])
        rng = Random(SEED + k)
        rows = []
        for _ in range(1000):
            x = tuple(rng.choice(("A","B","C","D")) for _ in range(k))
            z = list(rng.choice(("A","B","C","D")) for _ in range(k))
            z[rng.randrange(k)] = None
            rows.append(check(x, tuple(z), h+1, k <= 9))
        out["synthetic"][str(k)] = summarize(rows)
    return out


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
        assert result == json.loads((HERE/"expected.json").read_text())
        print("All strict-voter certificate checks passed.")
