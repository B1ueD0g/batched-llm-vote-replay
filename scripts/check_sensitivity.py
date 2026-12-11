"""Post hoc sensitivity checks for the frozen JSS panel. Python 3.10+, stdlib.

Use python3 -B scripts/check_sensitivity.py [path/to/data]. No model runs.
All comparisons keep the original endpoints. Off always precedes reset-on in
the *analysis*, regardless of acquisition order. None is an observed parse
failure, never an imputation for an unavailable run. Unknown records stop the
check rather than entering the denominator. Inspect inputs retain slot order.
"""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import runpy

APC = "jss_apc_off_reset"
METAL = "metal"
OFFLINE = "voter"
MUTANT_SHA = "b94d179998915e2ebc23784341738da46fd83559435d1f0416642708279bf9f0"


def read(path):
    return json.loads(path.read_bytes())


def identity(row):
    return row["question"], row["batch"]


def vote(labels, rule="strict"):
    """Direct count, independently checked against the two archived variants."""
    valid = [x for x in labels if x is not None]
    if rule == "strict" and len(valid) < 5:
        return None
    required = len(valid) // 2 + 1 if rule == "valid" else 3
    return next((v for v, count in Counter(valid).items() if count >= required), None)


def action(labels, gold):
    val = vote(labels)
    if val is None:
        state = "format_abstention" if None in labels else "no_majority"
    else:
        state = "correct_release" if val == gold else "wrong_release"
    return {"answer": val, "state": state}


def summarize(rows, rule="strict"):
    changed = set()
    before = after = introduced = removed = 0
    for row in rows:
        a, b = (vote(row[k], rule) for k in ("x", "z"))
        if a != b:
            changed.add(identity(row))
        a_wrong = a not in (None, row["gold"])
        b_wrong = b not in (None, row["gold"])
        before += a_wrong
        after += b_wrong
        introduced += b_wrong and not a_wrong
        removed += a_wrong and not b_wrong
    return (
        len(rows),
        len(changed),
        len({q for q, _ in changed}),
        before,
        after,
        introduced,
        removed,
    ), changed


def load_panel(root):
    metal = root / METAL
    plan = read(metal / "freeze.json")
    questions = {q["id"]: q for q in plan["questions"]}
    assert len(questions) == len(plan["questions"]) == 50
    stats = read(metal / "results/summary.json")["tests"]
    variants = Path(__file__).resolve().parent / "voter" / "mutants.py"
    # Execute only the pinned, previously archived pure voter functions.
    assert sha256(variants.read_bytes()).hexdigest() == MUTANT_SHA
    variants = runpy.run_path(str(variants))["VARIANTS"]
    cohorts = defaultdict(list)
    for line in (metal / "results/pairs.jsonl").read_bytes().splitlines():
        row = json.loads(line)
        assert row["gold"] == questions[row["question"]]["gold"]
        for side, outcome in (("x", "before"), ("z", "after")):
            labels = row[side]
            assert len(labels) == 5 and action(labels, row["gold"]) == row[outcome]
            for rule, name in (
                ("three", "ignore_failed_parse"),
                ("valid", "majority_of_valid_inputs"),
            ):
                assert vote(labels, rule) == variants[name][1](labels)
        assert (vote(row["x"]) != vote(row["z"])) == row["decision_changed"]
        cohorts[row["cohort"]].append(row)
    assert set(cohorts) == set(stats) and sum(map(len, cohorts.values())) == 1600
    for name, rows in cohorts.items():
        ref = stats[name]
        assert ref["unknown"] == 0, f"{name}: unknown observations, no imputation allowed"
        assert ref["planned"] == ref["observed"] == len(rows)
        expected = {
            (q, i)
            for q in questions
            for i in (
                [questions[q]["matched_anchor"]]
                if "_single_" in name
                else range(10 if name == APC else 5)
            )
        }
        assert len(expected) == len(rows) and {identity(r) for r in rows} == expected
        counts, _ = summarize(rows)
        assert (counts[1], counts[5], counts[6]) == (
            ref["decision_changes"],
            ref["wrong_release_introduced"],
            ref["wrong_release_removed"],
        )
    print(
        "Paired observations: 1600 verified, 0 unknown. Strict actions and both alternative rules checked."
    )
    return plan, cohorts


def strata(root, plan, physical):
    print(
        "APC strata: pairs, changed decisions, affected questions, wrong off/on, introduced, removed"
    )
    groups = {"all": physical}
    for arm in ("anchor", "cyclic"):
        groups[arm] = [r for r in physical if r["arm"] == arm]
    assert all((r["batch"] < 5) == (r["arm"] == "anchor") for r in physical)
    # The two profile orders are different blocks of questions, not a crossover.
    restored = set()
    for chunk in plan["profile_order"]:
        ids = [q["id"] for q in plan["questions"][slice(*chunk["range"])]]
        groups[chunk["profiles"][0] + "-first"] = [r for r in physical if r["question"] in ids]
        path = root / METAL / "records" / f"off-{chunk['chunk']}.suffix.jsonl.gz"
        with gzip.open(path, "rb") as file:
            suffix = [json.loads(s) for s in file if s.startswith(b'{"kind":"end",')]
        assert [(r["question_id"], r["arm"], r["batch"]) for r in suffix] == [
            (q["id"], a, b)
            for q in plan["questions"][slice(*chunk["range"])][-4:]
            for a, b in q["order"]
        ]
        restored.update(r["question_id"] for r in suffix)
    assert len(restored) == 8
    groups["without-restored"] = [r for r in physical if r["question"] not in restored]
    groups["restored-only"] = [r for r in physical if r["question"] in restored]
    expected = {
        "all": (500, 33, 20, 58, 58, 6, 6),
        "anchor": (250, 16, 14, 33, 31, 2, 4),
        "cyclic": (250, 17, 15, 25, 27, 4, 2),
        "off-first": (250, 20, 11, 26, 30, 5, 1),
        "reset-first": (250, 13, 9, 32, 28, 1, 5),
        "without-restored": (420, 26, 15, 53, 53, 5, 5),
        "restored-only": (80, 7, 5, 5, 5, 1, 1),
    }
    assert groups.keys() == expected.keys()
    for name, rows in groups.items():
        counts, _ = summarize(rows)
        assert counts == expected[name], (name, counts)
        print(name, *counts)
    shared = [{q for q, _ in summarize(groups[a])[1]} for a in ("anchor", "cyclic")]
    assert len(shared[0] & shared[1]) == 9
    print("Changed questions shared by anchors and physical donors:", len(shared[0] & shared[1]))


def alternatives(cohorts):
    print(
        "Rules (three = 3 of 5 ignoring invalid, valid = majority of valid): APC as above; overlap with strict; changed cyclic off/on, single off/on, exact off/on"
    )
    strict = summarize(cohorts[APC])[1]
    expected = {
        "strict": (500, 33, 20, 58, 58, 6, 6, 33, 1, 1, 0, 1, 0, 0),
        "three": (500, 29, 18, 67, 67, 5, 5, 24, 1, 1, 0, 0, 0, 0),
        "valid": (500, 39, 25, 70, 71, 8, 7, 24, 1, 2, 1, 1, 0, 0),
    }
    for rule, target in expected.items():
        apc, changed = summarize(cohorts[APC], rule)
        counts = tuple(
            summarize(cohorts[f"jss_{arm}_{profile}"], rule)[0][1]
            for arm in ("cyc", "single", "exact")
            for profile in ("off", "reset")
        )
        result = (*apc, len(changed & strict), *counts)
        assert result == target, (rule, result)
        print(rule, *result)


def overlap(cohorts):
    # Only original anchors can be matched across both kinds of intervention.
    physical = {identity(r): r for r in cohorts[APC] if r["arm"] == "anchor"}
    indexed = {name: {identity(r): r for r in rows} for name, rows in cohorts.items()}
    changes = {}
    for name, rows in indexed.items():
        if name == APC:
            continue
        source = "x" if name.endswith("_off") else "z"
        for key, row in rows.items():
            assert row["x"] == physical[key][source]
            if row["decision_changed"]:
                changes[name, *key] = row
    cases = [
        ("cyc_off", "1231", 0, "400", None, True),
        ("cyc_reset", "1134", 0, "60", None, False),
        ("single_reset", "1293", 4, None, "71", False),
    ]
    assert len(changes) == len(cases)
    print("Changed references: question, zero-based anchor, method, paired APC, assembled vote")
    for method, number, index, a, b, same_change in cases:
        q = "GSM8K-test-" + number
        row, pair = changes["jss_" + method, q, index], physical[q, index]
        assert (vote(row["x"]), vote(row["z"])) == (a, b)
        if same_change:
            assert (row["x"], row["z"]) == (pair["x"], pair["z"])
        else:
            assert pair["x"] == pair["z"] and pair["terminal_changes"] == 0
        print(number, index, method, (vote(pair["x"]), vote(pair["z"])), (a, b))
    assert not any(r["decision_changed"] for r in cohorts[APC] if r["question"].endswith("1134"))
    assert not indexed["jss_cyc_reset"]["GSM8K-test-1293", 4]["decision_changed"]
    # Check the interpretation of parser failures under each alternative.
    row = indexed["jss_single_reset"]["GSM8K-test-1293", 4]
    assert vote(row["x"], "three") == vote(row["z"], "three") == "71"
    for arm in ("cyc", "single"):
        row = indexed[f"jss_{arm}_reset"]["GSM8K-test-0090", 0]
        assert not row["decision_changed"] and row["gold"] == "24"
        assert vote(row["x"], "valid") is None and vote(row["z"], "valid") == "18"


def grade_vector(labels, gold):
    return tuple(None if x is None else ("C" if x == gold else "I") for x in labels)


def inspect(root, physical):
    """Compare ordered vectors globally. One vector may occur in multiple pairs."""
    raw = {identity(r): r for r in physical}
    adapter = read(root / OFFLINE / "prospective/apc/pairs.json")["pairs"]
    assert len(adapter) == len(raw) == 500 and {identity(r) for r in adapter} == raw.keys()
    for row in adapter:
        assert all(row[side] == raw[identity(row)][side] for side in ("x", "z"))
    data = read(root / OFFLINE / "inspect-ai/prospective-results.json")["results"]["grade_projected"]
    endpoints, domain, different, missed = set(), set(), set(), {}
    pair_inputs = pair_vectors = endpoint_hits = mixed_hits = 0
    by_pair = {}
    for saved in data["rows"]:
        key = identity(saved)
        item = raw.pop(key)
        x, z = (grade_vector(item[k], item["gold"]) for k in ("x", "z"))
        assert (x, z) == (tuple(saved["off"]), tuple(saved["reset"]))
        vectors = set(product(*map(set, zip(x, z))))
        probes = {tuple(v["labels"]): (v["legacy"], v["fixed"]) for v in saved["probe_outcomes"]}
        # Independent scalar check on discrete grades. The legacy tie uses first occurrence.
        diffs = {}
        for labels in vectors:
            scored = Counter(grade for grade in labels if grade is not None)
            if scored:
                winner, n = scored.most_common(1)[0]
                if n < 3:
                    diffs[labels] = (winner, None)
        assert probes == diffs and len(probes) == saved["differing_mixes"]
        assert len(vectors) == saved["case_count"]
        assert [i for i, v in enumerate((x, z)) if v in probes] == saved["endpoint_differences"]
        endpoints.update((x, z))
        domain.update(vectors)
        different.update(probes)
        by_pair[key] = vectors
        pair_inputs += len({x, z})
        pair_vectors += len(vectors)
        endpoint_hits += bool({x, z} & probes.keys())
        mixed_hits += bool(probes)
        if probes and not {x, z} & probes.keys():
            missed[key] = set(probes)
    assert not raw
    assert (pair_inputs, pair_vectors, endpoint_hits, mixed_hits) == (631, 711, 52, 56)
    assert set(missed) == {identity(v) for v in data["only_mixed_input_detectable"]}
    totals = len(endpoints), len(domain), len(endpoints & different), len(different)
    assert totals == (129, 143, 50, 60)
    novel = domain - endpoints
    questions = defaultdict(set)
    for (q, _), vectors in by_pair.items():
        questions[q[-4:]].update(vectors & novel)
    relevant = {q: len(v & different) for q, v in questions.items() if v}
    assert relevant == {"0031": 1, "0321": 1, "0339": 2, "0652": 5, "0732": 1, "0799": 0}
    local = {q[-4:]: len(v & novel) for (q, _), v in missed.items()}
    assert local == {"0031": 1, "0321": 1, "0732": 1, "1162": 0}
    print("Inspect grade endpoints/all, distinguishing endpoints/all")
    print(
        "within-pair inputs; hits in pairs:", pair_inputs, pair_vectors, endpoint_hits, mixed_hits
    )
    print("globally distinct ordered vectors:", *totals)
    print("questions with new inputs (count of new distinguishing vectors):", relevant)
    print("pair-only witnesses (count of new distinguishing vectors):", local)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "archive",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data",
    )
    if not __debug__:
        cli.error("Verification requires Python assertions. Remove -O.")
    root = cli.parse_args().archive.resolve()
    plan, cohorts = load_panel(root)
    strata(root, plan, cohorts[APC])
    alternatives(cohorts)
    overlap(cohorts)
    inspect(root, cohorts[APC])


if __name__ == "__main__":
    main()
