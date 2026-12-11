"""Freeze deterministic candidate selection before measuring benign voter regressions."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import file_digest
from itertools import combinations, product
import json
from pathlib import Path


BUDGETS = (0, 1, 2, 4, 8)
STRATEGIES = (
    "endpoint_only", "first_change", "greedy_coverage",
    "greedy_certificate", "minimum_certificate",
)


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as fh:
        json.dump(obj, fh, sort_keys=True, ensure_ascii=False, indent=2)
        fh.write("\n")


def sha(path):
    with path.open("rb") as fh:
        return file_digest(fh, "sha256").hexdigest()


def numeric(values):
    return tuple(Decimal(v) if v is not None else None for v in values)


def as_json(values):
    return [str(v) if v is not None else None for v in values]


def oracle(values):
    """Independent direct specification. Ignore ordering, require all five valid."""
    if len(values) != 5:
        raise ValueError("five inputs required")
    if any(v is None for v in values):
        return None
    witnesses = {values[i] for i, j, k in combinations(range(5), 3)
                 if values[i] == values[j] == values[k]}
    assert len(witnesses) < 2
    return next(iter(witnesses), None)


def domain(x, z):
    """Local bit i picks z[slot_i]; bits run over slots whose numeric labels differ."""
    slots = tuple(i for i in range(5) if x[i] != z[i])
    cases = {}
    for mask in range(1 << len(slots)):
        use = {slot for index, slot in enumerate(slots) if mask & (1 << index)}
        cases[mask] = tuple(z[i] if i in use else x[i] for i in range(5))
    return slots, cases


def exact_pins_from_domain(cases, target, reverse):
    """Independent exhaustive check: pin positional choices to the target endpoint."""
    full = max(cases)
    incumbent = cases[0 if reverse else full]
    assert target == oracle(incumbent)
    for test in sorted(cases, key=lambda x: (x.bit_count(), x)):
        if all(oracle(values) == target for mask, values in cases.items()
               if (mask & test == 0 if reverse else mask & test == test)):
            return test
    raise RuntimeError("No certificate found")


def count_certificate(x, z):
    """Counting construction from the IST manuscript, with exact end-vote scope."""
    target = oracle(z)
    if target is not None:
        pins = {i for i, value in enumerate(x) if value is None}
        forced = sum(old == new == target or (i in pins and new == target)
                     for i, (old, new) in enumerate(zip(x, z, strict=True)))
        promotions = [i for i, (old, new) in enumerate(zip(x, z, strict=True))
                      if i not in pins and old != target and new == target]
        return pins | set(promotions[:max(0, 3 - forced)])
    invalid = [set() if x[i] is None else {i} for i, value in enumerate(z) if value is None]
    support = Counter()
    remove = defaultdict(list)
    for i, (old, new) in enumerate(zip(x, z, strict=True)):
        support.update({old, new} - {None})
        if old is not None and old != new and new is not None:
            remove[old].append(i)
    deficits = {a: max(0, n - 2) for a, n in support.items()}
    if all(n <= len(remove[a]) for a, n in deficits.items()):
        invalid.append({i for a, n in deficits.items() for i in remove[a][:n]})
    return min(invalid, key=lambda pins: (len(pins), tuple(sorted(pins))))


def local_mask(slots, pins):
    return sum(1 << j for j, i in enumerate(slots) if i in pins)


def greedy_pins(cases, reverse):
    full = max(cases)
    target = oracle(cases[0 if reverse else full])
    decisions = {mask: oracle(values) for mask, values in cases.items()}
    pins = full
    for i in range(full.bit_length()):
        proposal = pins ^ (1 << i)
        if all(v == target for m, v in decisions.items()
               if (m & proposal == 0 if reverse else m & proposal == proposal)):
            pins = proposal
    return pins


def features(values, bits, width):
    """Generic pairwise choice and branch-guard coverage, independent of variants."""
    valid = [v for v in values if v is not None]
    votes = sorted(Counter(valid).values(), reverse=True)
    lead, runner = (votes + [0, 0])[:2]
    invalid_count = 5 - len(valid)
    low_dist = sum(bits & (1 << i) > 0 for i in range(width))
    hit = {
        ("validity/lead/runner", invalid_count, lead, runner),
        ("head/tail-validity", values[0] is not None, values[-1] is not None),
        ("distance-to-anchor", min(low_dist, width - low_dist)),
        ("invalid-count", invalid_count),
        ("leading-count", lead),
        ("runner-count", runner),
    }
    hit.update(("slot", a, bool(bits & (1 << a))) for a in range(width))
    hit.update(("pair", a, b, bool(bits & (1 << a)), bool(bits & (1 << b)))
               for a, b in combinations(range(width), 2))
    return hit


def rank_by_coverage(cases, base, eligible=None):
    all_features = {m: features(v, m, max(cases).bit_length()) for m, v in cases.items()}
    covered = set().union(*(all_features[m] for m in base))
    remaining = set(cases) - set(base)
    ranked = []
    while remaining:
        subset = remaining & eligible if eligible is not None else remaining
        allowed = subset if subset else remaining
        best = min(allowed, key=lambda m: (-len(all_features[m] - covered),
                                            min(m.bit_count(), (max(cases) ^ m).bit_count()), m))
        covered.update(all_features[best])
        remaining.remove(best)
        ranked.append(best)
    return ranked


def case_plan(record):
    x, z = numeric(record["x"]), numeric(record["z"])
    slots, cases = domain(x, z)
    full = max(cases)
    endpoints = sorted({0, full})
    minimum = [local_mask(slots, count_certificate(a, b)) for a, b in ((x, z), (z, x))]
    graph = [greedy_pins(cases, False), greedy_pins(cases, True)]
    for reverse, pins in enumerate(minimum):
        target = oracle(cases[0 if reverse else full])
        exhaustive = exact_pins_from_domain(cases, target, bool(reverse))
        assert pins.bit_count() == exhaustive.bit_count()
        assert all(oracle(labels) == target for m, labels in cases.items()
                   if (m & pins == 0 if reverse else m & pins == pins))
    eligible = lambda f, r: {m for m in cases if m & f == f or m & r == 0}
    # Try replacing just the first differing position, then other single-slot
    # changes and their rollback complements before broader subsets.
    first = sorted(set(cases) - set(endpoints),
                   key=lambda m: (min(m.bit_count(), (full ^ m).bit_count()),
                                  m.bit_count(), m))
    rankings = {
        "endpoint_only": [],
        "first_change": first,
        "greedy_coverage": rank_by_coverage(cases, endpoints),
        "greedy_certificate": rank_by_coverage(cases, endpoints, eligible(*graph)),
        "minimum_certificate": rank_by_coverage(cases, endpoints, eligible(*minimum)),
    }
    assert all(len(order) == len(set(order)) and not set(order) & set(endpoints)
               for order in rankings.values())
    serialized = {k: v for k, v in record.items() if k not in {"x", "z"}}
    return serialized | {
        "changed_slots": list(slots), "expected_endpoint_actions": as_json((oracle(x), oracle(z))),
        "endpoint_masks": endpoints, "minimum_pins": minimum, "greedy_pins": graph,
        "rankings": rankings,
    }


def freeze(pairs_path, directory):
    import mutants
    data = json.loads(pairs_path.read_text())
    tests = [case_plan(row) for row in data["pairs"]]
    observed = {(t["cohort"], t["question"], t["batch"]) for t in tests}
    assert len(observed) == len(tests) == 650
    pinned = {
        "voter_spec": "Five parsed decimals required, unique answer appearing at least three times; otherwise abstain. Parse-invalid is None. Score released label or abstain.",
        "endpoint_plan": "Same distinct endpoints first. Focal budget is two new voter tests per pair. Budgets 0,1,4,8 are a sensitivity curve.",
        "test_data": "Use all 590 verified Mode B and 60 APC reset vs fresh off fixed-seed pairs. Prior witness GSM8K-test-0341 is separated from fresh assessment but retained in the artifact.",
        "mutants": {key: family for key, (family, _) in mutants.VARIANTS.items()},
        "baseline_tradeoff": "Exact and greedy pin solvers get identical labels. Greedy-coverage baseline uses same labels/features and picks any unused hybrid; exact and greedy certificates prioritize tests inside either sufficient cube then both fall back to unrestricted coverage. No selector tests a mutant or sees failures at design time.",
        "non_equivalence": "Brute-force distinct behavioral signatures against an independent oracle on all six-to-the-fifth abstract vectors (recheck on recorded support); exclude an equivalent suite, never relabel unexposed functional variants as production defects.",
        "generalization": "New-to-this-voter-comparison retrospective validation. All historical captures already exist; no population inference or provenance of jointly reachable model executions is inferred.",
        "families": ["validity", "threshold", "indexing", "counting", "fallback"],
        "test_budgets": BUDGETS, "strategies": STRATEGIES,
        "input_sha256": sha(pairs_path), "plan_sha256": None,
        "scripts": {name: sha(directory/name) for name in ("capture_pairs.py", "voter_eval.py", "mutants.py")},
    }
    write_json(directory / "selection.json", tests)
    pinned["plan_sha256"] = sha(directory / "selection.json")
    write_json(directory / "experiment-lock.json", pinned)
    print(f"Frozen {len(tests)} pairs and {len(pinned['mutants'])} possible mutations before evaluation")


def stratum_cohort(group):
    return "APC" if group.startswith("APC") else "B"


def strata(record):
    group = stratum_cohort(record["cohort"])
    is_prior = group == "APC" and record["question"].endswith("-0341")
    return ("all", group, record["cohort"],
            (f"{group}/prior-known" if is_prior else f"{group}/excluding-prior-0341"),
            f"{group}/{'endpoints-equal' if record['expected_endpoint_actions'][0] == record['expected_endpoint_actions'][1] else 'endpoint-action-change'}")


def abstract_check(variants):
    alphabet = (None, Decimal("-1.1"), Decimal("0"), Decimal(".5"), Decimal("1.1"), Decimal("2"))
    points = tuple(product(alphabet, repeat=5))
    expected = tuple(oracle(p) for p in points)
    signatures = {}
    for name, (_, voter) in variants.items():
        signature = tuple(voter(p) for p in points)
        assert signature != expected, f"Correct-equivalent variant on declared domain: {name}"
        for prev, other in signatures.items():
            assert other != signature, f"Behavioral duplicate on declared domain: {prev}, {name}"
        signatures[name] = signature
    return {name: sum(x != y for x, y in zip(expected, signature, strict=True))
            for name, signature in signatures.items()}


def assess(pairs_path, directory):
    import mutants
    lock = json.loads((directory / "experiment-lock.json").read_text())
    assert lock["scripts"] == {name: sha(directory/name) for name in lock["scripts"]}
    assert lock["input_sha256"] == sha(pairs_path)
    path = directory / "selection.json"
    assert lock["plan_sha256"] == sha(path)
    pairs = json.loads(pairs_path.read_text())["pairs"]
    plan = json.loads(path.read_text())
    assert len(pairs) == len(plan)
    non_equivalence = abstract_check(mutants.VARIANTS)
    summary = defaultdict(Counter)
    detected = defaultdict(set)
    unique_queries = defaultdict(set)
    faults_by_question = defaultdict(set)
    detected_on_pairs = defaultdict(set)
    witnesses = []
    coverage = defaultdict(Counter)
    actual = []
    for pair, layout in zip(pairs, plan, strict=True):
        assert all(pair[k] == layout[k] for k in ("cohort", "batch", "question"))
        slots, cases = domain(numeric(pair["x"]), numeric(pair["z"]))
        endpoints = set(layout["endpoint_masks"])
        active = strata(layout)
        correct = {m: oracle(test) for m, test in cases.items()}
        assert as_json((correct[0], correct[max(cases)])) == layout["expected_endpoint_actions"]
        defects = {}
        for name, (family, voter) in mutants.VARIANTS.items():
            failures = {}
            for m, test in cases.items():
                changed = voter(test)
                if changed != correct[m]:
                    failures[m] = changed
            if failures:
                defects[name] = failures
        for group in active:
            coverage[group].update({
                "pairs": 1, "different_labels": bool(slots),
                "different_endpoint_actions": correct[0] != correct[max(cases)],
                "distinct_hybrids": len(cases),
                "detected_reference_failures": 0,
                "non_equivalent_mutants_observable": len(defects),
            })
            # Any extra choices from the two solver orderings are retained in the
            # feasibility metrics even when there is no observable faulty voter.
            for direction, exact, greedy in zip(("forward", "reverse"), layout["minimum_pins"],
                                                 layout["greedy_pins"], strict=True):
                coverage[group]["exact_" + direction + "_pin_total"] += exact.bit_count()
                coverage[group]["greedy_" + direction + "_pin_total"] += greedy.bit_count()
                coverage[group]["greedy_" + direction + "_larger"] += greedy.bit_count() > exact.bit_count()
        endpoint_escapes = {name for name, fail in defects.items() if not set(fail) & endpoints}
        if endpoint_escapes:
            for name in sorted(endpoint_escapes):
                fail = defects[name]
                mask = min(fail, key=lambda m: (min(m.bit_count(), (max(cases) ^ m).bit_count()), m))
                witnesses.append({"cohort": pair["cohort"], "question": pair["question"], "batch": pair["batch"],
                                  "mutant": name, "known_prior": pair["question"].endswith("-0341"),
                                  "test_mask": mask, "test": as_json(cases[mask]),
                                  "expected_and_actual": as_json((correct[mask], fail[mask])),
                                  "different_slots": list(slots)})
        for b in BUDGETS + ("exhaustive",):
            methods = STRATEGIES if b != "exhaustive" else ("exhaustive",)
            for mode in methods:
                budget = len(cases) - len(endpoints) if b == "exhaustive" else b
                extra = (sorted(set(cases) - endpoints) if mode == "exhaustive"
                         else layout["rankings"][mode][:budget])
                calls = endpoints | set(extra)
                hits = {name for name, fail in defects.items() if set(fail) & calls}
                new = hits & endpoint_escapes
                kind = (mode, str(b))
                for group in active:
                    skey = (group, *kind)
                    summary[skey].update({"actual_unique_calls": len(calls), "offered_extra_budget": budget,
                                         "actual_extra_unique_calls": len(extra),
                                         "mutant_pair_detections": len(hits),
                                         "endpoint_escape_pair_detections": len(new),
                                         "pairs_with_any_detection": bool(hits),
                                         "pairs_with_endpoint_escape_detection": bool(new),
                                         "wrong_release_in_detected_cases": sum(
                                             any(mask in calls and value is not None for mask, value in defects[name].items())
                                             for name in hits)})
                    detected[skey].update(hits)
                    detected_on_pairs[skey].update((pair["cohort"], pair["question"], pair["batch"], code) for code in hits)
                    unique_queries[skey].update(cases[m] for m in calls)
                    faults_by_question[skey].update((pair["question"], code) for code in hits)
        actual.append({"cohort": pair["cohort"], "question": pair["question"], "batch": pair["batch"],
                       "observable_voter_variants": sorted(defects),
                       "endpoint_escape_voter_variants": sorted(endpoint_escapes)})
    budgets = []
    for key, metrics in sorted(summary.items()):
        names = sorted(detected[key])
        budgets.append({"stratum": key[0], "test_selection": key[1], "extra_budget_per_pair": key[2],
                        **metrics, "functional_variants_detected": len(names),
                        "families_detected": len({mutants.VARIANTS[n][0] for n in names}),
                        "distinct_vote_vectors": len(unique_queries[key]),
                        "distinct_question_variant_pairs": len(faults_by_question[key]),
                        "variant_names": names})
    relative = {}
    for group in sorted(coverage):
        for b in BUDGETS:
            own = detected_on_pairs[group, "minimum_certificate", str(b)]
            for control in ("endpoint_only", "first_change", "greedy_coverage", "greedy_certificate"):
                other = detected_on_pairs[group, control, str(b)]
                relative[f"{group}/{control}/k{b}"] = {
                    "gains": len(own - other), "losses": len(other - own),
                    "questions_with_gains": len({r[1] for r in own - other}),
                    "questions_with_losses": len({r[1] for r in other - own}),
                }
    output = {
        "experiments": budgets, "locations_with_endpoints_missed_witnesses": witnesses,
        "coverage": {k: dict(v) for k, v in sorted(coverage.items())},
        "functional_variants_non_equivalence": non_equivalence,
        "same_budget_relative_detection": relative, "pair_diagnostics": actual,
    }
    return output


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("verb", choices=("freeze", "evaluate", "verify"))
    parser.add_argument("--pairs", type=Path, default=Path("pairs.json"))
    parser.add_argument("--directory", type=Path, default=Path("."))
    args = parser.parse_args()
    if args.verb == "freeze":
        freeze(args.pairs, args.directory)
        return
    result = assess(args.pairs, args.directory)
    output = args.directory / "results.json"
    if args.verb == "evaluate":
        write_json(output, result)
    else:
        assert json.loads(output.read_text()) == result
    for row in result["experiments"]:
        if row["stratum"] in {"all", "B", "APC", "APC/excluding-prior-0341"} and row["extra_budget_per_pair"] in ("2", "exhaustive"):
            print(row["stratum"], row["test_selection"], row["actual_unique_calls"],
                  row["functional_variants_detected"], row["mutant_pair_detections"],
                  row["endpoint_escape_pair_detections"], row["distinct_question_variant_pairs"], sep="\t")


if __name__ == "__main__":
    main()
