"""Rebuild the ten-question report, or recapture it on the original stack."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest, sha256
from itertools import permutations
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import gzip
import json
import math
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MAIN = "61ce526eace3adbb88a59ec128952fc2f73d84511a68530a212f239c25f229da"
PLAN = "ae0a820be89d539cd6daff49e25c039effe70d33ebb2cbc5a62b57e6561f032c"
PROFILES = ("trial", "restart", "reverse", "off")
ARMS = ("cyclic", "shift", "margin", "parse")
K = range(5)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def require(test, msg):
    if not test:
        raise ValueError(msg)


def bits(*args):
    return sha256(json.dumps(args, separators=(",", ":")).encode()).digest()


def seed(*args):
    value = int.from_bytes(bits("JSS-holdout-20261212", *args)[:8], "big")
    return f"{value & ((1 << 63) - 1):016x}"


def setup(base, gsm8k=None):
    scripts = base / "scripts"
    initial = base / "data/metal/freeze.json"
    for path, expected in [
        (initial, MAIN),
        (HERE / "plan.json", PLAN),
        (scripts / "analyze_apc50.py", "093ed93bff41477f8ab9bcc1f4ce27643dd7b46d7516f5b0ab44a87712f50e90"),
        (scripts / "verify_metal_independently.py", "52e0173c36c1e5158120d31f1253dc5cf846a63d60e62ecff9ff78e1683f4960"),
        (scripts / "run_apc50.py", "0d33032f2b771fc042facc6f093fd6cd567581431d3f150dd29336928754a933"),
    ]:
        require(digest(path) == expected, f"Digest mismatch for {path.name}")
    main = json.loads(initial.read_bytes())
    plan = json.loads((HERE / "plan.json").read_bytes())
    require(tuple(plan["profiles"]) == PROFILES, "Profile sequence")
    for key in ("versions", "checkpoint_sha256"):
        require(main[key] == plan[key], key)
    for path, expected in [(HERE / "trial.py", plan["source"]),
                           (HERE / "exclusions.json", plan["original"]),
                           (scripts / "score_natural.py", plan["scorer"]),
                           (HERE.parent / "acquisition/model_audit.py", plan["probe"])]:
        require(digest(path) == expected, f"Digest mismatch for {path.name}")
    require(main["nondata_hashes"]["legacy_instrumentation"] == plan["probe"] and
            main["nondata_hashes"]["source_scorer"] == plan["scorer"], "Probe or scorer")
    sys.path.insert(0, str(scripts))
    import analyze_apc50 as reader
    parse, scorer_sha = reader.numeric_scorer()
    require(scorer_sha == plan["scorer"], "Scorer source")
    reader.verify_plan(main)
    excluded = json.loads((HERE / "exclusions.json").read_bytes())
    require(len(set(excluded)) == len(excluded) == 616, "Exclusions")
    roster = sorted(set(range(1, 1320)).difference(excluded),
                    key=lambda i: bits("fivefromone-jss-v1-2026-12-11", "rank", i))
    require(len(roster) == 703 and roster[:50] == [q["number"] for q in main["questions"]],
            "Historical roster")
    require([q["id"] for q in plan["questions"]] ==
            [f"GSM8K-test-{i:04d}" for i in roster[50:60]], "Held-out roster")
    for q in plan["questions"]:
        name = q["id"]
        anchors = [[seed(name, "anchor", i, j) for j in K] for i in K]
        require(q["anchor"] == anchors and len(set(sum(anchors, []))) == 25, name)
        choices = [(0, *p) for p in permutations(range(1, 5)) if p != (1, 2, 3, 4)]
        require(tuple(q["offsets"]) == min(choices, key=lambda x: bits("shifts-v1", name, x)),
                f"{name} column shifts")
        order = sorted([[arm, i] for arm in ARMS for i in K],
                       key=lambda cell: bits("trials-v1", name, cell))
        require(q["order"] == order, f"{name} schedule")
    if gsm8k is not None:
        require(digest(gsm8k) == main["dataset_sha256"], "GSM8K test split")
        raw = subprocess.check_output([sys.executable, "-I", "-B", HERE / "trial.py",
                                       "plan", initial, gsm8k])
        require(raw == (HERE / "plan.json").read_bytes(), "Full plan reconstruction")
    return plan, reader, parse


def choose(labels, arm):
    """Select from completed anchor labels only, retaining original row tie breaks."""
    def rank(i):
        valid = Counter(x for x in labels[i] if x is not None)
        top, runner_up = (sorted(valid.values(), reverse=True) + [0, 0])[:2]
        if arm == "margin":
            return top - runner_up, i
        return abs(4 - sum(valid.values())), -top, i
    return min(K, key=rank)


def expected(q, labels, arm, i):
    if arm == "anchor":
        seeds = q["anchor"][i]
    elif arm in ("cyclic", "shift"):
        offsets = K if arm == "cyclic" else q["offsets"]
        seeds = [q["anchor"][(i - offsets[j]) % 5][j] for j in K]
    else:
        require(arm in ("margin", "parse"), "Unknown schedule")
        r = choose(labels, arm)
        seeds = [seed(q["id"], "fresh", r, i, j) for j in K]
        seeds[i] = q["anchor"][r][i]
    return {"prompt_hex": q["prompt_hex"], "seeds": seeds, "batch": i}


def read_profile(root, profile, plan, reader, parse):
    # For packaging, hash the decompressed stream. Never choose between stale twins.
    raw = root / f"{profile}.jsonl"
    gz = raw.with_suffix(".jsonl.gz")
    require(raw.is_file() != gz.is_file(), f"Need one trace for {profile}")
    stream = raw.open("rb") if raw.is_file() else gzip.open(gz, "rb")
    stream_hash = sha256()
    groups = {}
    active = profile != "off"
    mode = "reset" if active else "off"

    def record():
        line = stream.readline()
        if not line:
            raise ValueError(f"Unexpected EOF in {profile}. Unverified groups remain unknown.")
        stream_hash.update(line)
        return json.loads(line)

    with stream:
        meta = record()
        require(meta["kind"] == "meta" and meta["profile"] == profile and
                meta["plan_sha"] == PLAN and meta["apc"] is active and
                meta["block_size"] > 0, f"{profile} metadata")
        for q in plan["questions"]:
            name = q["id"]
            labels = {}
            order = [["anchor", i] for i in (reversed(K) if profile == "reverse" else K)]
            if profile == "trial":
                order += q["order"]
            for arm, i in order:
                key = (name, arm, i)
                spec = expected(q, labels, arm, i)
                begin = record()
                require(begin["kind"] == "begin" and key not in groups and key ==
                        tuple(begin[k] for k in ("question_id", "arm", "batch")), f"{profile} order {key}")
                require([r["external_id"] for r in begin["requests"]] ==
                        [f"{mode}:{name}:{arm}:{i}:{j}" for j in K], f"{key} external IDs")
                steps = []
                end = record()
                while end["kind"] == "paged_step":
                    steps.append(end)
                    end = record()
                require(end["kind"] == "end" and math.isfinite(end["seconds"]) and end["seconds"] > 0,
                        f"{key} missing verified timing")
                g = reader.check_group(begin, steps, end, spec, parse, mode, meta["block_size"])
                groups[key] = g
                if arm == "anchor":
                    labels[i] = [v["parsed"] for v in g["outputs"]]
        require(stream.read(1) == b"", f"Extra data in {profile}")
    return groups, stream_hash.hexdigest(), meta["block_size"]


def cross_check(root, profile, groups, digest_expected):
    """Pass unmodified events to the second 1.0.0 reader via its metadata alias."""
    import verify_metal_independently as other
    raw = root / f"{profile}.jsonl"
    stream = raw.open("rb") if raw.is_file() else gzip.open(raw.with_suffix(".jsonl.gz"), "rb")
    check = sha256()
    with TemporaryDirectory(prefix="heldout-check-") as folder, stream:
        path = Path(folder) / "capture.jsonl"
        with path.open("xb") as out:
            line = stream.readline()
            check.update(line)
            meta = json.loads(line)
            meta["active_apc"] = meta["apc"]
            out.write(json.dumps(meta).encode("utf8") + b"\n")
            for block in iter(lambda: stream.read(1 << 20), b""):
                out.write(block)
                check.update(block)
        require(check.hexdigest() == digest_expected, "Input changed between readers")
        parse = other.scorer(Path(other.__file__).with_name("score_natural.py"))
        mode = "off" if profile == "off" else "reset"
        recovered, evidence, order = other.read_capture(path, mode, PLAN, parse)
    require(order == list(groups), f"{profile} readers disagree on order")
    for key, g in groups.items():
        r = recovered[key]
        require(g["outputs"] == r["outputs"] and g["prefill_rows"] == r["prefill_rows"]
                and g["forward_rows"] == r["prefill_rows"] + r["decode_rows"],
                f"Reader discrepancy in {key}")
    require(evidence["coverage"]["keys"] == sum(g["native_keys"] for g in groups.values()),
            f"{profile} key count")
    return evidence


def cost(groups):
    items = list(groups)
    seconds = [g["seconds"] for g in items]
    return {"calls": len(items), "seconds": round(math.fsum(seconds), 6),
            "median_seconds": round(median(seconds), 6),
            "requests_with_prefix_hits": sum(h > 0 for g in items for h in g["hits"]),
            **{key: sum(g[key] for g in items)
               for key in ("native_keys", "prefill_rows", "forward_rows")}}


def summary(rows):
    def questions(filtered):
        return sorted({r["question"] for r in filtered})

    def wrong(row, side):
        return row[side]["state"] == "wrong_release"

    changed = [r for r in rows if r["decision_changed"]]
    introduced = [r for r in rows if wrong(r, "after") and not wrong(r, "before")]
    removed = [r for r in rows if wrong(r, "before") and not wrong(r, "after")]
    return {
        "references": len(rows), "slots": len(rows) * 5, "questions": len(questions(rows)),
        "terminal_changes": sum(r["terminal_changes"] for r in rows),
        "label_changes": sum(r["label_changes"] for r in rows),
        "decision_changes": len(changed), "wrong_introduced": len(introduced),
        "wrong_removed": len(removed),
        "questions_terminal": questions(r for r in rows if r["terminal_changes"]),
        "batches_with_terminal_changes": sum(bool(r["terminal_changes"]) for r in rows),
        "batches_with_label_changes": sum(bool(r["label_changes"]) for r in rows),
        "questions_label": questions(r for r in rows if r["label_changes"]),
        "questions_decision": questions(changed), "questions_wrong_introduced": questions(introduced),
        "questions_wrong_removed": questions(removed),
        "state_transitions": dict(Counter(r["before"]["state"] + "->" + r["after"]["state"]
                                          for r in rows)),
    }


def independently_check_vote(row):
    def vote(labels):
        if None in labels:
            return {"answer": None, "state": "format_abstention"}
        winners = [v for v in set(labels) if labels.count(v) >= 3]
        if not winners:
            return {"answer": None, "state": "no_majority"}
        return {"answer": winners[0],
                "state": "correct_release" if winners[0] == row["gold"] else "wrong_release"}
    require(vote(row["x"]) == row["before"] and vote(row["z"]) == row["after"],
            f"Vote disagreement {row['question']}")


def assemble(questions, trial, reader):
    pairs = {arm: {} for arm in ARMS}
    targets = {}
    for q in questions:
        name = q["id"]
        anchors = [trial[name, "anchor", i] for i in K]
        labels = [[o["parsed"] for o in g["outputs"]] for g in anchors]
        targets[name] = {arm: choose(labels, arm) for arm in ("margin", "parse")}
        for arm in ARMS:
            if arm in ("cyclic", "shift"):
                indices = K
                offsets = K if arm == "cyclic" else q["offsets"]
            else:
                indices = [targets[name][arm]]
            for i in indices:
                sources = ([(i + d) % 5 for d in offsets] if arm in ("cyclic", "shift")
                           else list(K))
                require(sorted(sources) == list(K), f"{name} donor reuse in one reference")
                donor = {"outputs": [trial[name, arm, src]["outputs"][j]
                                     for j, src in enumerate(sources)]}
                pairs[arm][name, i] = reader.make_row(arm, q, "anchor", i, anchors[i], donor)
    common = {}
    for target in ("margin", "parse"):
        cells = pairs[target].keys()
        common[target] = {arm: summary([pairs[arm][key] for key in cells])
                          for arm in ("cyclic", "shift", target)}
    return pairs, targets, common


def build(root, plan, reader, parse):
    profiles = {}
    metadata = {}
    for profile in PROFILES:
        groups, sha, block = read_profile(root, profile, plan, reader, parse)
        require(len(groups) == (250 if profile == "trial" else 50), f"{profile} incomplete")
        profiles[profile] = groups
        metadata[profile] = {"jsonl_sha256": sha, "block_size": block, **cost(groups.values()),
                             "cross_check": cross_check(root, profile, groups, sha)}
    require(len(set(m["block_size"] for m in metadata.values())) == 1, "Inconsistent block sizes")
    trial = profiles["trial"]
    questions = plan["questions"]
    pairs, targets, common = assemble(questions, trial, reader)
    physical = {}
    for left, right in (("trial", "restart"), ("trial", "reverse"), ("off", "trial"),
                        ("off", "restart"), ("off", "reverse"), ("restart", "reverse")):
        method = f"{left}_to_{right}"
        physical[method] = [
            reader.make_row(method, q, "anchor", i, profiles[left][q["id"], "anchor", i],
                            profiles[right][q["id"], "anchor", i]) for q in questions for i in K]
    rows = [r for table in pairs.values() for r in table.values()]
    rows.extend(r for table in physical.values() for r in table)
    for row in rows:
        independently_check_vote(row)
    same_target = [name for name, picks in targets.items() if picks["margin"] == picks["parse"]]
    same_target_pairs = []
    for q in questions:
        name = q["id"]
        if name in same_target:
            for i in K:
                a, b = trial[name, "margin", i], trial[name, "parse", i]
                row = reader.make_row("margin_to_parse", q, "anchor", i, a, b)
                independently_check_vote(row)
                same_target_pairs.append(row)
    rows.extend(same_target_pairs)
    for group in pairs.values():
        for (name, i), row in group.items():
            key = (name, "anchor", i)
            row["repeat_terminal_stability"] = reader.stability(trial[key], profiles["restart"][key])
            row["reverse_terminal_stability"] = reader.stability(trial[key], profiles["reverse"][key])
    return {
        "plan_sha256": PLAN, "main_sha256": MAIN,
        "profiles": metadata, "total": cost(g for p in profiles.values() for g in p.values()),
        "trial_work": {arm: cost(g for key, g in trial.items() if key[1] == arm)
                       for arm in ("anchor", *ARMS)},
        "assembled": {arm: summary(list(table.values())) for arm, table in pairs.items()},
        "selected_anchor_indices": targets,
        "same_anchor_assembled": common,
        "same_target_questions": same_target,
        "margin_to_parse_identical_seed_batches": summary(same_target_pairs),
        "physical": {method: summary(group) for method, group in physical.items()},
        "nonidentical_pairs": [r for r in rows if r["terminal_changes"] or r["label_changes"]
                               or r["diagnostic_state_changed"]],
    }


def recapture(model, dest, base, plan):
    """Run a new acquisition only if explicitly requested, never into archived files."""
    acquisition = HERE.parent / "acquisition"
    probe = acquisition / "model_audit.py"
    require(digest(probe) == plan["probe"], "Wrong probe")
    require(not dest.exists() and not any(dest.is_relative_to(p) for p in (base, HERE.parent, model)),
            "Choose a new capture directory outside the release, supplement and checkpoint")
    subprocess.run([sys.executable, "-I", "-B", acquisition / "replay.py", "preflight",
                    "--base", base, "--model", model], check=True)
    dest.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="heldout-") as temp:
        for src, relative in [
            (probe, "04_IST转投工作稿/reviewer-evidence/vllm-metal-apc/confirmation/model_audit.py"),
            (base / "scripts/score_natural.py", "02_复现/原始实验记录/实验05_GSM8K正式验证/score_natural.py"),
        ]:
            target = Path(temp) / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)
        for profile in PROFILES:
            subprocess.run([sys.executable, "-I", "-B", HERE / "trial.py", temp, model,
                            profile, dest / f"{profile}.jsonl"], check=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path, help="Extracted JSS 1.0.0 release directory")
    cli.add_argument("--gsm8k", type=Path, help="Optional original GSM8K test JSONL for full plan check")
    cli.add_argument("--captures", type=Path, default=HERE, help="Directory containing all four traces")
    cli.add_argument("--model", type=Path, help="Explicitly start a new Metal run in a new --captures directory")
    cli.add_argument("--write", action="store_true", help="Write a new report, refusing to overwrite")
    args = cli.parse_args()
    if not __debug__:
        cli.error("Assertions must be enabled.")
    root, base = args.captures.resolve(), args.base.resolve()
    plan, reader, parse = setup(base, args.gsm8k)
    if args.model:
        if not args.write:
            cli.error("New capture requires --captures and --write.")
        recapture(args.model.resolve(), root, base, plan)
    report = build(root, plan, reader, parse)
    payload = (json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
               + "\n").encode("utf8")
    path = root / "report.json"
    if args.write:
        with path.open("xb") as out:
            out.write(payload)
    require(path.read_bytes() == payload, "Recomputed report differs from report.json")
    print("Verified", report["total"]["calls"], "calls and", report["total"]["native_keys"],
          "sampling keys. Report SHA-256", sha256(payload).hexdigest())
    for section in ("assembled", "physical"):
        for key, summary_ in report[section].items():
            print(section, key, {metric: summary_[metric] for metric in
                  ("references", "terminal_changes", "label_changes", "decision_changes",
                   "wrong_introduced", "wrong_removed")})


if __name__ == "__main__":
    main()
