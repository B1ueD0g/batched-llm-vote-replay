"""Extract same-slot Mode B and exact-seed APC reset pairs using archived verifiers."""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import file_digest
import json
from pathlib import Path
import runpy
import subprocess
import sys


def sha(path):
    with path.open("rb") as fh:
        return file_digest(fh, "sha256").hexdigest()


def writable(path, value):
    with path.open("x", encoding="utf-8") as fh:
        json.dump(value, fh, sort_keys=True, ensure_ascii=False, indent=2)
        fh.write("\n")


def encoded(values):
    return [str(Decimal(value)) if value is not None else None for value in values]


def row(group, question, batch, x, z):
    return {"cohort": group, "question": question, "batch": batch,
            "x": encoded(x), "z": encoded(z)}


def native(paper, work, evidence):
    loc = evidence / "decision-certificates"
    sys.path.insert(0, str(loc))
    original = sys.argv
    sys.argv = [str(loc / "audit.py"), str(paper)]
    try:
        audit = runpy.run_path(str(loc / "audit.py"))
    finally:
        sys.argv = original
    panels = {
        "native-B-original-3": (3, audit["public_capture"]("baseline", "parallel", 3)),
        "native-B-followup-4": (4, audit["native_capture"](work / "four-question-followup", 4)),
        "native-B-terminal-holdout-32": (32, audit["native_capture"](evidence / "parallel-scale", 32)),
        "native-B-decision-holdout-20": (20, audit["native_capture"](evidence / "native-decision-holdout", 20, prospective=True)),
    }
    pairs = []
    for group, (size, (schedule, capture, parse)) in panels.items():
        for question, batch, x, z in audit["aligned_groups"](schedule, capture, parse, size, "B"):
            pairs.append(row(group, question, batch, x, z))
    assert len(pairs) == 590
    assert len({p["question"] for p in pairs}) == 59
    assert all(n == 10 for n in Counter(p["question"] for p in pairs).values())
    return pairs


def check_hash_entries(root, requested):
    hashes = {label.lstrip("./"): digest for digest, label in
              (s.split(None, 1) for s in (root / "SHA256SUMS").read_text().splitlines())}
    for file in requested:
        assert sha(root / file) == hashes[file], file
    return {file: hashes[file] for file in requested}


def apc(paper, evidence):
    root = evidence / "vllm-metal-apc"
    off = root / "disabled-repeat/fresh-disabled.jsonl"
    baseline = evidence / "vllm-metal-endpoint/prereg.json"
    plan = root / "compare_policy.py"
    reset_paths = [root / "captures/cold.jsonl", root / "confirmation/captures/cold.jsonl"]
    verified = ["compare_policy.py", str(off.relative_to(root)),
                "policy-vs-fresh-disabled.json", "freeze.json", "confirmation/freeze.json"]
    verified.extend(str(path.relative_to(root)) for path in reset_paths)
    verified.extend(["captures/warm.jsonl", "confirmation/captures/warm.jsonl"])
    checked = check_hash_entries(root, verified)
    check_hash_entries(evidence / "vllm-metal-endpoint", ["prereg.json"])
    recomputed = subprocess.run([sys.executable, "-B", str(plan), str(paper), str(root),
                                 str(baseline), str(off)], check=True, capture_output=True)
    assert json.loads(recomputed.stdout) == json.loads((root / "policy-vs-fresh-disabled.json").read_text())

    sys.path.insert(0, str(evidence / "decision-certificates"))
    helpers = runpy.run_path(str(evidence / "decision-certificates/apc_cases.py"))
    load_calls = helpers["load_calls"]
    off_groups = load_calls([off])
    reset_groups = load_calls(reset_paths)
    assert len(off_groups) == 60 and off_groups.keys() == reset_groups.keys()
    records = []
    for question, batch in sorted(off_groups):
        key = question, batch
        a, b = off_groups[key], reset_groups[key]
        assert [v["seed"] for v in a] == [v["seed"] for v in b]
        records.append(row("APC-fixed-seed-reset", question, batch,
                           [v["parsed"] for v in a], [v["parsed"] for v in b]))
    return records, checked | {"../vllm-metal-endpoint/prereg.json": sha(baseline)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", type=Path, help="Archive root containing 02_复现 and 04_IST转投工作稿")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    paper = args.paper.resolve(strict=True)
    work = paper / "04_IST转投工作稿"
    evidence = work / "reviewer-evidence"
    # Authenticate the code of the original pair-producing verifier itself.
    audit_root = evidence / "decision-certificates"
    native_tools = check_hash_entries(audit_root, ["audit.py", "certificate.py", "apc_cases.py"])
    a = native(paper, work, evidence)
    b, apc_inputs = apc(paper, evidence)
    obj = {"schema": 1, "question_axis": "distinct GSM8K question", "pairs": a + b,
           "source_digests": {"reviewer-evidence/decision-certificates": native_tools,
                              "reviewer-evidence/vllm-metal-apc": apc_inputs},
           "notes": "Independently rechecked all captured endpoints via archived verifiers; only cold APC pair per question and batch retained; direction in B is determined by the ordered schedule and retained as distinct batch IDs."}
    writable(args.output, obj)
    print(json.dumps({"counts": dict(Counter(row["cohort"] for row in a + b
                                            )), "rows": len(a + b)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
