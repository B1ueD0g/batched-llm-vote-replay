"""Replay an upstream scalar aggregation change on frozen Five from One labels."""
import argparse
import ast
from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
from decimal import Decimal
from hashlib import file_digest
from itertools import combinations, product
import json
import math
from pathlib import Path
from typing import Any, Callable, Literal, Union, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator


ROOT = Path(__file__).resolve().parent
REVISIONS = {
    "before": "af9496422b034fdd5ecbea30c6fa09b25b0796b8",
    "after": "21f72452f1538c413d8c0548711491b90c38fa93",
}
CAPTURES = (
    "vllm-metal-apc/disabled-repeat/fresh-disabled.jsonl",
    "vllm-metal-apc/captures/cold.jsonl",
    "vllm-metal-apc/confirmation/captures/cold.jsonl",
)
PLAN = "vllm-metal-endpoint/prereg.json"
BUDGETS = (2, 3, 4, 5, 8)
REDUCER_FUNCTIONS = {
    "mode_score", "majority_score", "_count_scalar", "_first_scored",
    "_is_unscored", "_is_reducible", "_nan_score", "_reduced_score",
    "_with_panel_metadata", "_unscored_reason",
}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def snapshot(path, required_nodes):
    tree = ast.parse(path.read_text(), filename=str(path))
    selected = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in required_nodes:
            selected.append(node)
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in required_nodes for target in node.targets
        ):
            selected.append(node)
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in required_nodes:
                selected.append(node)
    return compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec")


def load_reducer(stage):
    path = ROOT / stage
    namespace = dict(globals(), ScoreReducer=Callable, ProvenanceData=BaseModel)
    # Registration is irrelevant to direct scalar reducer calls. The extracted
    # upstream model/algorithm bodies are unchanged. Provenance is never set.
    namespace["score_reducer"] = lambda **_: lambda fn: fn
    exec(snapshot(path / "_metric.py", {"ScoreReason", "Value", "UNCHANGED", "ScoreEdit", "Score"}), namespace)
    exec(snapshot(path / "reducer.py", REDUCER_FUNCTIONS), namespace)
    name = "mode_score" if stage == "before" else "majority_score"
    reducer = namespace[name]()
    score_class = namespace["Score"]

    def apply(labels):
        scores = [score_class(value=x) if x is not None else score_class.unscored(reason="grader_failed")
                  for x in labels]
        value = reducer(scores).value
        return None if isinstance(value, float) and math.isnan(value) else value

    return apply


def load_calls(paths):
    result = {}
    for path in paths:
        for line in path.open(encoding="utf-8"):
            record = json.loads(line)
            if record["kind"] != "end" or record["arm"] != "main":
                continue
            key = record["question_id"], record["batch"]
            slots = sorted(record["outputs"], key=lambda x: x["slot"])
            assert [x["slot"] for x in slots] == list(range(5)) and key not in result
            result[key] = slots
    return result


def freeze(evidence, target):
    paths = [evidence / name for name in CAPTURES]
    old, new = load_calls(paths[:1]), load_calls(paths[1:])
    plan = evidence / PLAN
    gold = {x["id"]: x["gold"] for x in json.loads(plan.read_text())["questions"]}
    assert set(old) == set(new) and len(old) == 60 and len(gold) == 6
    pairs = []
    for qid, batch in sorted(old):
        x, z = old[qid, batch], new[qid, batch]
        assert [t["seed"] for t in x] == [t["seed"] for t in z]
        pairs.append({"question": qid, "batch": batch, "gold": gold[qid],
                      "off": [t["parsed"] for t in x], "reset": [t["parsed"] for t in z]})
    payload = {
        "revisions": REVISIONS,
        "references": ["https://github.com/UKGovernmentBEIS/inspect_ai/issues/4721",
                       "https://github.com/UKGovernmentBEIS/inspect_ai/pull/4769"],
        "source_sha256": {f"{rev}/{part}": digest(ROOT / rev / part)
                          for rev in REVISIONS for part in ("reducer.py", "_metric.py", "_model.py", "LICENSE")},
        "inputs": {name: digest(evidence / name) for name in (*CAPTURES, PLAN)},
        "cohort": "All 60 historical fixed-seed APC-off vs reset-on pairs. No new inference or case selection.",
        "views": ["categorical_scalar", "grade_projected"],
        "endpoints": "numeric response labels as generic scalar categories; separate GSM8K gold projection to C/I with NaN for parse failures",
        "budget": BUDGETS,
        "freeze_program_sha256": digest(Path(__file__)),
        "pairs": pairs,
    }
    target.write_text(json.dumps(payload, indent=2) + "\n")


def spec(labels):
    for label, count in Counter(x for x in labels if x is not None).items():
        if count > len(labels) // 2:
            return label
    return None


def minimum_pins(source, anchor):
    """Exact pinning for absolute majority with withheld (NaN) votes."""
    goal = spec(anchor)
    threshold = len(anchor) // 2 + 1
    if goal is not None:
        already_fixed = sum(a == b == goal for a, b in zip(source, anchor, strict=True))
        candidates = [i for i, (a, b) in enumerate(zip(source, anchor, strict=True)) if a != goal and b == goal]
        return tuple(candidates[:max(0, threshold - already_fixed)])
    capacity = Counter(label for a, b in zip(source, anchor, strict=True)
                       for label in ({a, b} - {None}))
    removable = {label: [i for i, (a, b) in enumerate(zip(source, anchor, strict=True))
                         if a == label and b != label] for label in capacity}
    return tuple(sorted(i for label, total in capacity.items()
                        for i in removable[label][:max(0, total - threshold + 1)]))


def mixtures(x, z):
    return list(product(*[tuple(dict.fromkeys((a, b))) for a, b in zip(x, z, strict=True)]))


def choose_order(x, z):
    domain = mixtures(x, z)
    change = lambda a, b: sum(y != w for y, w in zip(a, b, strict=True))
    endpoints = list(dict.fromkeys((x, z)))
    remaining = [v for v in domain if v not in endpoints]
    ids = {v: i for i, v in enumerate(domain)}
    near_end = sorted(remaining, key=lambda v: (min(change(v, x), change(v, z)), ids[v]))
    by_margin = sorted(remaining, key=lambda v: (
        abs(max(Counter(a for a in v if a is not None).values(), default=0) * 2 - len(v)),
        min(change(v, x), change(v, z)), ids[v],
    ))
    coverage = []
    for source, anchor in ((x, z), (z, x)):
        pins = minimum_pins(source, anchor)
        good = lambda p: [v for v in domain if all(v[i] == anchor[i] for i in p)]
        assert all(spec(v) == spec(anchor) for v in good(pins))
        assert not any(all(spec(v) == spec(anchor) for v in good(candidate))
                       for size in range(len(pins)) for candidate in combinations(range(len(anchor)), size))
        coverage.extend(good(pins))
    certified = [v for v in by_margin if v in coverage]
    spill = [v for v in by_margin if v not in coverage]
    return domain, {"endpoint_only": endpoints, "nearest_endpoints": endpoints + near_end,
                    "threshold_margin": endpoints + by_margin,
                    "certificate_then_margin": endpoints + certified + spill}


def functional_cases():
    # The upstream issue's missing grader and order-sensitive C/I tie case.
    return [
        (("C", "I", None), "C", None),
        (("I", "C", None), "I", None),
        (("C", "C", None), "C", "C"),
        ((None, None, None), None, None),
    ]


def analyze(frozen):
    f = json.loads(frozen.read_text())
    for part, sha in f["source_sha256"].items():
        assert digest(ROOT / part) == sha, part
    assert f["freeze_program_sha256"] == digest(Path(__file__))
    before, after = load_reducer("before"), load_reducer("after")
    for labels, old, new in functional_cases():
        assert before(labels) == old and after(labels) == new == spec(labels)

    results = {}
    for view in f["views"]:
        rows = []
        for p in f["pairs"]:
            def projection(labels):
                if view == "categorical_scalar":
                    return tuple(labels)
                return tuple(None if lab is None else "C" if Decimal(lab) == Decimal(p["gold"]) else "I"
                             for lab in labels)

            x, z = projection(p["off"]), projection(p["reset"])
            domain, orders = choose_order(x, z)
            assert all(after(v) == spec(v) for v in domain)
            differences = {v: (before(v), after(v)) for v in domain if before(v) != after(v)}
            indices = {v: i for i, v in enumerate(domain)}
            detection = {}
            for name, order in orders.items():
                detection[name] = {str(b): {"calls": min(b, len(order)), "found": any(v in differences for v in order[:b])}
                                   for b in BUDGETS}
            rows.append({"question": p["question"], "batch": p["batch"], "off": x, "reset": z,
                         "endpoint_differences": [i for i, v in enumerate((x, z)) if v in differences],
                         "case_count": len(domain), "differing_mixes": len(differences),
                         "probe_outcomes": [dict(labels=v, legacy=o, fixed=n) for v,(o,n) in differences.items()],
                         "decisions": detection})
        results[view] = {
            "pairs": len(rows),
            "with_differences_any_mix": sum(row["differing_mixes"] > 0 for row in rows),
            "with_differences_at_endpoint": sum(bool(row["endpoint_differences"]) for row in rows),
            "only_mixed_input_detectable": [dict(question=q["question"], batch=q["batch"])
                                           for q in rows if q["differing_mixes"] and not q["endpoint_differences"]],
            "coverage": {
                name: {str(b): {
                    "detected_pairs": sum(row["decisions"][name][str(b)]["found"] for row in rows),
                    "voter_inputs": sum(row["decisions"][name][str(b)]["calls"] for row in rows),
                } for b in BUDGETS}
                for name in rows[0]["decisions"]
            },
            "rows": rows,
        }
    return {"historical_bug": "Inspect issue #4721", "revisions": f["revisions"],
            "frozen_sha256": digest(frozen), "upstream_control_cases_passed": len(functional_cases()),
            "results": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--freeze", type=Path, help="Read-only historical reviewer-evidence directory")
    g.add_argument("--check", type=Path, help="Frozen paired labels JSON")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.freeze:
        freeze(args.freeze, args.out)
    else:
        args.out.write_text(json.dumps(analyze(args.check), indent=2) + "\n")
