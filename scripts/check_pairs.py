"""Recount the JSS pair tables, voter witnesses and instrumented loop times.

Run with Python 3.10+ from the repository root. Supply a different archive
root as the optional first argument. No model, network access or writes required.
"""

import argparse
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from statistics import median


def evidence_root():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "archive",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parents[1] / "data",
    )
    if not __debug__:
        cli.error("Run without -O to enable the verification assertions.")
    return cli.parse_args().archive.resolve()


def read(path):
    return json.loads(path.read_bytes())


def ordered_records(metal, plan):
    """Rejoin complete question blocks and verify the accepted raw stream hashes."""
    checks = (metal / "results/verified-capture.sha256").read_text().splitlines()
    hashes = {Path(name).name: digest for digest, name in (line.split() for line in checks)}
    plan_hash = sha256((metal / "freeze.json").read_bytes()).hexdigest()
    for profile in ("off", "reset"):
        for chunk, entry in enumerate(plan["profile_order"]):
            stem = f"{profile}-{chunk}"
            parts = ("partial.", "suffix.") if profile == "off" else ("",)
            questions = iter(plan["questions"][slice(*entry["range"])])
            digest = sha256()
            for part in parts:
                path = metal / "records" / f"{stem}.{part}jsonl.gz"
                with gzip.open(path, "rb") as trace:
                    header = next(trace)
                    meta = json.loads(header)
                    assert (meta["profile"], meta["chunk"], meta["plan_sha"]) == (
                        profile,
                        chunk,
                        plan_hash,
                    )
                    if part != "suffix.":
                        digest.update(header)
                    lines, ends = [], []
                    for line in trace:
                        if not line.endswith(b"\n"):
                            assert part == "partial."
                            break
                        lines.append(line)
                        if line.startswith(b'{"kind":"end",'):
                            ends.append(json.loads(line))
                        # Each question contains four arms of five complete calls.
                        if len(ends) == 20:
                            question = next(questions)
                            expected = [
                                (question["id"], arm, rank) for arm, rank in question["order"]
                            ]
                            actual = [(r["question_id"], r["arm"], r["batch"]) for r in ends]
                            assert actual == expected
                            for raw in lines:
                                digest.update(raw)
                            yield profile, lines, ends
                            lines, ends = [], []
                    # An interrupted partial block is replaced in full by its continuation.
                    assert not lines or part == "partial."
            assert next(questions, None) is None
            assert digest.hexdigest() == hashes[f"{stem}.jsonl"]


def timings(metal, plan):
    """The monotonic timer starts after enqueue and ends before the final record write."""
    summary = read(metal / "results/summary.json")
    seconds = defaultdict(list)
    for profile, _, ends in ordered_records(metal, plan):
        for record in ends:
            seconds[profile, record["arm"]].append(record["seconds"])
    for profile in ("off", "reset"):
        for arm in ("anchor", "exact", "cyclic", "single"):
            times = seconds[profile, arm]
            work = summary["work"][profile][arm]
            assert len(times) == work["calls"] == 250 and min(times) > 0
            total = sum(times)
            assert abs(total - work["walltime_s_instrumented"]) < 1e-7
            print(
                f"{profile:5} {arm:6} 250 calls, {work['forward_rows']} forward rows, "
                f"total {total:.2f} s, mean {total/len(times):.3f} s, median {median(times):.3f} s"
            )
        # Subtract before rounding the totals displayed in the paper.
        delta = sum(seconds[profile, "cyclic"]) - sum(seconds[profile, "single"])
        assert round(delta, 2) == {"off": -5.70, "reset": 13.19}[profile]
        print(f"{profile}: cyclic minus single-target = {delta:+.2f} s")


def strict_vote(vector):
    if None in vector:
        return None
    answer, count = Counter(vector).most_common(1)[0]
    return answer if count >= 3 else None


def pinned_slots(target, outcomes, changed_slots):
    """Enumerate pin sets in increasing size, independently of the counting algorithm."""
    wanted = outcomes[target]
    for size in range(len(changed_slots) + 1):
        for pins in combinations(changed_slots, size):
            if all(
                answer == wanted or any(v[i] != target[i] for i in pins)
                for v, answer in outcomes.items()
            ):
                return pins
    raise AssertionError("Even fixing all changed positions failed")


def pairs_from_archive(metal):
    for line in (metal / "results/pairs.jsonl").read_text().splitlines():
        row = json.loads(line)
        x, z = row["x"], row["z"]
        assert len(x) == len(z) == 5
        assert sum(a != b for a, b in zip(x, z)) == row["label_changes"]
        assert len(row["terminal_shift_locations"]) == row["terminal_changes"]
        assert (strict_vote(x), strict_vote(z)) == (row["before"]["answer"], row["after"]["answer"])
        assert (strict_vote(x) != strict_vote(z)) == row["decision_changed"]
        assert int(row["decision_changed"]) <= row["label_changes"] <= row["terminal_changes"]
        yield row


def progression(name, rows, expected):
    counts = (
        len(rows),
        sum(r["terminal_changes"] > 0 for r in rows),
        sum(r["label_changes"] > 0 for r in rows),
        sum(r["decision_changed"] for r in rows),
        sum(r["label_changes"] >= 2 for r in rows),
    )
    assert counts == expected, (name, counts)
    print(name, counts)


def check_physical(physical):
    assert all(
        r["apc_reset_hit_slots"] == 4
        and r["apc_reset_cached_tokens_by_slot"][0] == 0
        and min(r["apc_reset_cached_tokens_by_slot"][1:]) > 0
        for r in physical
    )
    terminal = sum(t["slot"] == 0 for r in physical for t in r["terminal_shift_locations"])
    label = sum(r["x"][0] != r["z"][0] for r in physical)
    assert (terminal, label) == (112, 72)
    print("Uncached first slot, changed outputs and labels:", terminal, label)
    assert sum(r["terminal_changes"] for r in physical) == 503
    assert sum(r["label_changes"] for r in physical) == 369
    assert Counter(r["label_changes"] for r in physical) == {0: 255, 1: 151, 2: 67, 3: 24, 4: 3}
    changed = [r for r in physical if r["decision_changed"]]
    assert len({r["question"] for r in changed}) == 20
    assert sum(None in r["x"] or None in r["z"] for r in changed) == 13
    states = ("correct_release", "wrong_release", "no_majority", "format_abstention")
    transitions = Counter((r["before"]["state"], r["after"]["state"]) for r in physical)
    matrix = [[transitions[x, z] for z in states] for x in states]
    assert matrix == [[105, 1, 6, 6], [0, 52, 5, 1], [5, 3, 161, 21], [4, 2, 14, 114]]
    assert sum(matrix[1]) == sum(row[1] for row in matrix) == 58
    new_errors = [r for r in changed if r["after"]["state"] == "wrong_release"]
    assert len(new_errors) == 6 and len({r["question"] for r in new_errors}) == 4
    assert sum(r["before"]["state"] == "wrong_release" for r in changed) == 6
    print("APC transitions, rows off and columns reset-on:", matrix)


def check_mixtures(physical, archive):
    agreeing = eligible = endpoint_count = input_count = 0
    forward = reverse = 0
    sizes, witnesses = Counter(), []
    for row in physical:
        x, z = tuple(row["x"]), tuple(row["z"])
        slots = [j for j in range(5) if x[j] != z[j]]
        domains = [tuple(dict.fromkeys(pair)) for pair in zip(x, z)]
        outcomes = {v: strict_vote(v) for v in product(*domains)}
        endpoint_count += len({x, z})
        input_count += len(outcomes)
        assert len(outcomes) == 2 ** len(slots)
        pin_x = pinned_slots(x, outcomes, slots)
        pin_z = pinned_slots(z, outcomes, slots)
        forward += len(pin_z)
        reverse += len(pin_x)
        if outcomes[x] != outcomes[z]:
            sizes[len(pin_z)] += 1
            continue
        agreeing += 1
        eligible += len(slots) >= 2
        witness = next((v for v, action in outcomes.items() if action != outcomes[x]), None)
        if witness is not None:
            witnesses.append((row["question"], row["batch"], outcomes[witness]))
            print(
                "Offline witness",
                row["question"],
                "batch",
                row["batch"],
                x,
                z,
                "gold",
                row["gold"],
                "endpoint",
                outcomes[x],
                "mixture",
                witness,
                "action",
                outcomes[witness],
                "one-based pins x and z",
                [j + 1 for j in pin_x],
                [j + 1 for j in pin_z],
            )
    assert (endpoint_count, input_count, agreeing, eligible) == (745, 1065, 467, 82)
    assert sorted(witnesses) == [("GSM8K-test-0689", 2, "90"), ("GSM8K-test-0709", 8, "168")]
    assert (forward, reverse) == (42, 37) and sizes == {1: 28, 2: 3, 3: 2}
    coverage = read(archive / "voter/prospective/apc/results.json")["coverage"]["all"]
    for method in ("greedy", "exact"):
        assert coverage[f"{method}_forward_pin_total"] == forward
        assert coverage[f"{method}_reverse_pin_total"] == reverse
    print("Endpoint and exhaustive inputs:", endpoint_count, input_count)
    print("Agreeing endpoints, eligible pairs and witnesses:", agreeing, eligible, len(witnesses))
    print("Forward and reverse pins:", forward, reverse, "changed-vote pin counts:", dict(sizes))


def check_projection(physical, archive):
    """Cross-check the archived Inspect reducer results against the reconstructed grade inputs."""
    inspect = read(archive / "voter/inspect-ai/prospective-results.json")["results"]
    by_batch = {(r["question"], r["batch"]): r for r in physical}
    assert len(by_batch) == 500
    histogram, extra = Counter(), []
    for grades in inspect["grade_projected"]["rows"]:
        row = by_batch.pop((grades["question"], grades["batch"]))
        for key, labels in (("off", row["x"]), ("reset", row["z"])):
            assert [
                None if lab is None else "C" if lab == row["gold"] else "I" for lab in labels
            ] == grades[key]
        d = sum(a != b for a, b in zip(grades["off"], grades["reset"]))
        assert 2**d == grades["case_count"]
        histogram[d] += 1
        if grades["differing_mixes"] and not grades["endpoint_differences"]:
            extra.append((grades["question"], grades["batch"]))
            assert d == 2
    assert not by_batch and histogram == {0: 369, 1: 97, 2: 31, 3: 3}
    assert sorted(extra) == [
        ("GSM8K-test-0031", 4),
        ("GSM8K-test-0321", 3),
        ("GSM8K-test-0732", 9),
        ("GSM8K-test-1162", 8),
    ]
    print("Projected d=0..3:", [histogram[i] for i in range(4)], "extra Inspect witnesses:", extra)


def main(archive):
    metal = archive / "metal"
    plan = read(metal / "freeze.json")
    timings(metal, plan)
    cohorts = defaultdict(list)
    for pair in pairs_from_archive(metal):
        cohorts[pair["cohort"]].append(pair)
    physical = cohorts["jss_apc_off_reset"]
    print("Pairs, any output change, any label change, decision change, new mixtures possible")
    progression("APC", physical, (500, 309, 245, 33, 94))
    progression(
        "APC anchors", [r for r in physical if r["arm"] == "anchor"], (250, 152, 121, 16, 49)
    )
    progression(
        "APC donors", [r for r in physical if r["arm"] == "cyclic"], (250, 157, 124, 17, 45)
    )
    progression("Cyclic off", cohorts["jss_cyc_off"], (250, 8, 4, 1, 0))
    progression("Cyclic reset-on", cohorts["jss_cyc_reset"], (250, 11, 6, 1, 0))
    progression("Single-target off", cohorts["jss_single_off"], (50, 3, 3, 0, 0))
    progression("Single-target reset-on", cohorts["jss_single_reset"], (50, 3, 2, 1, 0))
    for profile in ("off", "reset"):
        progression("Exact " + profile, cohorts["jss_exact_" + profile], (250, 0, 0, 0, 0))
        # An anchor is shared only if both question and the original batch agree.
        ids = {(r["question"], r["batch"]) for r in cohorts["jss_single_" + profile]}
        common = [r for r in cohorts["jss_cyc_" + profile] if (r["question"], r["batch"]) in ids]
        progression("Cyclic, common anchors " + profile, common, (50, 1, 1, 0, 0))
    check_physical(physical)
    check_mixtures(physical, archive)
    check_projection(physical, archive)


if __name__ == "__main__":
    main(evidence_root())
