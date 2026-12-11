"""Recompute summary.json and pairs.jsonl from four assembled raw shards.

This offline edition retains the original group checks, scheduling tests,
pair construction and report serialization. It loads the frozen scorer next
to this file instead of importing the acquisition environment. Reference
SHA-256 digests for the authors' analysis, runner and scoring probe follow.

analyze_apc50.py  e84ea5e67a6eba83b060cc84bbdbf9bd284f38ace8513afc01f62f6aee24c9a0
run_apc50.py      0c4a409e8ad3eeaaf64fae40c1d8fa3f6d2932987ab42e5422fb0208d2e1f0d4
model_audit.py    0ed63570fbf9e5973b27e62e4b90fb4b1a75519e69dea1239b76cb232a5b64e9
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import blake2b, sha256
import json
from pathlib import Path
import re
import runpy
from run_apc50 import read, sha, unique_write

# These constants come from the acquisition script run_apc50.py.
WIDTH = 5
ARM_NAMES = ("anchor", "cyclic", "exact", "single")


# The study probe's numeric scorer, with the score module resolved locally.
def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def numeric_scorer():
    score = Path(__file__).resolve().with_name("score_natural.py")
    module = runpy.run_path(str(score))
    pattern = re.compile(re.escape("Final: ") + "(" + module["EXACT_NUMBER"] + ")")

    def parse(text, terminal):
        lane = {"terminal": terminal, "text_hex": text.encode().hex()}
        status, answer, _ = module["parse_line"](lane, pattern, "Final:", "any")
        return status, answer

    return parse, digest(score)


def assert_check(condition, message):
    if not condition:
        raise ValueError(message)


def key_from_inputs(seed, position):
    value = int.from_bytes(blake2b(
        f"vllm-metal-seed:{seed}:{position}".encode(), digest_size=8).digest(), "little")
    return [value >> 32, value & 0xffffffff]


def endpoint(row):
    return row["endpoint"], row["text"], row["token_ids"]


def decide(outputs, gold):
    labels = [x["parsed"] for x in outputs]
    if None in labels:
        return {"state": "format_abstention", "answer": None}
    label, count = Counter(labels).most_common(1)[0]
    if count < 3:
        return {"state": "no_majority", "answer": None}
    return {"state": "correct_release" if label == gold else "wrong_release", "answer": label}


def check_group(begin, steps, end, spec, parse, mode, block):
    coords = tuple(begin[k] for k in ("question_id", "arm", "batch"))
    assert_check(coords == tuple(end[k] for k in ("question_id", "arm", "batch")),
                 "begin/end group mismatch")
    assert_check(begin["prompt_sha256"] == sha256(bytes.fromhex(spec["prompt_hex"])).hexdigest(),
                 "prompt digest does not match freeze")
    assert_check(begin["exposure"] == mode and begin["reset_before"] is (mode != "off"),
                 "cache exposure/reset receipt mismatch")
    request_rows = begin["requests"]
    assert_check([o["slot"] for o in request_rows] == list(range(WIDTH)), "wrong initial slot order")
    assert_check([o["seed"] for o in request_rows] == [int(s, 16) for s in spec["seeds"]],
                 "native seed assignment does not match freeze")
    request = {o["internal_id"]: o for o in request_rows}
    assert_check(len(request) == WIDTH, "duplicate request identity")
    events = {rid: [] for rid in request}
    admits = {}
    prefill = {}
    widths = Counter()
    decode_widths = Counter()
    token_rows = 0
    for step in steps:
        packed = step["packed"]
        scheduled = step["num_scheduled_tokens"]
        assert_check(len(packed) == len(set(packed)) > 0 and set(packed) == set(scheduled)
                     and set(packed) <= request.keys(), "packed rows/request identity mismatch")
        cuts = step["cu_seqlens"]
        assert_check(len(cuts) == len(packed) + 1 and cuts[0] == 0 and all(
            b - a == scheduled[rid] for a, b, rid in zip(cuts, cuts[1:], packed)),
            "paged packing bounds do not match scheduler")
        token_rows += sum(scheduled.values())
        widths[len(packed)] += 1
        for rid, cached in step["new_request_prefix_counts"].items():
            assert_check(rid in request and rid not in admits, "invalid duplicate scheduler admission")
            admits[rid] = cached
        for rid, bounds in step["prefill"].items():
            assert_check(rid in request and rid not in prefill, "unexpected chunked/incomplete prefill")
            assert_check(scheduled.get(rid) == bounds[1], "prefill rows do not match scheduler")
            prefill[rid] = bounds
        decode_n = 0
        for event in step["samples"]:
            rid = event["request_id"]
            assert_check(rid in packed, "sampler request absent from packed row map")
            n = len(events[rid])
            seed = request[rid]["seed"]
            assert_check((event["seed"], event["position"]) == (seed, n)
                         and event["key_u32"] == key_from_inputs(seed, n),
                         "wrong or unobserved native sampler key")
            assert_check(event["phase"] == ("prefill" if n == 0 else "decode"),
                         "unexpected sampling phase")
            decode_n += n > 0
            events[rid].append(event["token_id"])
        decode_widths[decode_n] += 1
    assert_check(set(prefill) == set(admits) == set(request), "missing full scheduler/prefill evidence")
    assert_check(widths[WIDTH] and decode_widths[WIDTH], "no observed full-width decode")
    outputs = end["outputs"]
    assert_check([o["slot"] for o in outputs] == list(range(WIDTH)), "wrong final slot order")
    hits = []
    for out in outputs:
        rid = out["internal_id"]
        expected = request[rid]
        assert_check((out["slot"], out["seed"], out["external_id"])
                     == (expected["slot"], expected["seed"], expected["external_id"]),
                     "endpoint ownership mismatch")
        assert_check(events[rid] and events[rid] == out["token_ids"], "token commit mismatch")
        assert_check(out["endpoint"] in {"answer_line", "eog", "cap"} and
                     parse(out["text"], out["endpoint"]) == (out["parse_status"], out["parsed"]),
                     "endpoint parse or stopping mismatch")
        start, forwards, total = prefill[rid]
        assert_check(start == admits[rid] and start + forwards == out["prompt_tokens"] == total
                     and 0 <= start < total and start % block == 0, "incorrect cache rows")
        if out["num_cached_tokens"] is not None:
            assert_check(out["num_cached_tokens"] == start, "API cache counter conflicts with scheduler")
        if mode == "off":
            assert_check(start == 0, "cache hit observed with APC disabled")
        hits.append(start)
    if mode == "reset":
        assert_check(hits[0] == 0, "first request was already cached after reset")
    return {"outputs": outputs, "hits": hits, "full_width_steps": decode_widths[WIDTH],
            "native_keys": sum(map(len, events.values())),
            "prefill_rows": sum(value[1] for value in prefill.values()),
            "forward_rows": token_rows, "seconds": end["seconds"]}


def parse_shard(path, expected, profile, chunk, plan_hash, parse):
    groups = {}
    errors = []
    if not path.is_file():
        return groups, [{"shard": path.name, "reason": "missing shard"}]
    with path.open(encoding="utf8") as stream:
        try:
            meta = json.loads(next(stream))
        except (StopIteration, json.JSONDecodeError):
            return groups, [{"shard": path.name, "reason": "missing or partial metadata"}]
        assert_check(meta["kind"] == "meta" and meta["plan_sha"] == plan_hash
                     and meta["exposure"] == profile and meta["active_apc"] is (profile == "reset")
                     and meta["chunk"] == chunk and meta["platform"] == "MetalPlatform",
                     f"{path} invalid frozen run metadata")
        begin, steps, order = None, [], iter(expected)
        expected_coord = next(order, None)
        for i, line in enumerate(stream, 2):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                errors.append({"shard": path.name, "line": i, "reason": "partial or malformed raw line"})
                break
            if row["kind"] == "begin":
                assert_check(begin is None and expected_coord is not None,
                             "unexpected or overlapping begin")
                actual = tuple(row[k] for k in ("question_id", "arm", "batch"))
                assert_check(actual == expected_coord, "ran groups out of frozen order")
                begin, steps = row, []
            elif row["kind"] == "paged_step":
                assert_check(begin is not None, "paged step outside group")
                steps.append(row)
            elif row["kind"] == "end":
                assert_check(begin is not None, "end outside group")
                try:
                    groups[expected_coord] = check_group(begin, steps, row, expected[expected_coord],
                                                         parse, profile, meta["block_size"])
                except (ValueError, KeyError, TypeError) as err:
                    errors.append({"shard": path.name, "group": expected_coord, "reason": str(err)})
                expected_coord, begin, steps = next(order, None), None, []
            else:
                raise ValueError(f"Unknown record type {row['kind']}")
        if begin is not None:
            errors.append({"shard": path.name, "group": expected_coord, "reason": "unfinished group"})
    return groups, errors


def locate_endpoints(before, after):
    shifts = []
    for j, (x,z) in enumerate(zip(before,after,strict=True)):
        if endpoint(x) == endpoint(z):
            continue
        first = next((pos for pos,(a,b) in enumerate(zip(x["token_ids"],z["token_ids"],strict=False))
                      if a != b), None)
        shared_key = None if first is None else key_from_inputs(x["seed"],first)
        shifts.append({"slot": j, "first_unequal_shared_position": first, "verified_shared_native_key": shared_key,
                       "unequal_token_ids": None if first is None else [x["token_ids"][first],z["token_ids"][first]],
                       "committed_lengths": [len(x["token_ids"]),len(z["token_ids"])],
                       "stopping_statuses": [x["endpoint"],z["endpoint"]],
                       "parsed_labels": [x["parsed"],z["parsed"]]})
    return shifts


def make_row(cohort, q, arm, r, a, b, *, repeat=None):
    xa, zb = a["outputs"], b["outputs"]
    assert_check([v["seed"] for v in xa] == [v["seed"] for v in zb], "comparison changed own seeds")
    x, z = [o["parsed"] for o in xa], [o["parsed"] for o in zb]
    a, b = decide(xa, q["gold"]), decide(zb, q["gold"])
    changes = locate_endpoints(xa, zb)
    return dict(cohort=cohort, question=q["id"], arm=arm,
                batch=(r if arm == "anchor" else r + WIDTH),
                gold=q["gold"], x=x, z=z, before=a, after=b,
                terminal_changes=len(changes), terminal_shift_locations=changes,
                label_changes=sum(y != w for y, w in zip(x, z)),
                decision_changed=a["answer"] != b["answer"],
                diagnostic_state_changed=a != b, repeat_terminal_stability=repeat)


def summary_for(rows, expected):
    by_question = defaultdict(list)
    for row in rows:
        by_question[row["question"]].append(row)
    width = expected // 50
    complete = {qid: group for qid, group in by_question.items() if len(group) == width}
    stable = [row for row in rows if row["repeat_terminal_stability"] is True]
    verified_stable_changes = [row for row in stable if row["decision_changed"]]
    changed = [row for row in rows if row["decision_changed"]]
    term = [row for row in rows if row["terminal_changes"]]
    return {
        "observed": len(rows), "planned": expected, "unknown": expected - len(rows),
        "observed_questions": len(by_question),
        "complete_questions": len(complete),
        "any_shift_complete_questions": sum(any(x["decision_changed"] for x in group)
                                             for group in complete.values()),
        "strict_new_wrong_release_complete_questions": sum(any(
            x["decision_changed"] and x["after"]["state"]=="wrong_release"
            and x["before"]["state"]!="wrong_release" for x in group) for group in complete.values()),
        "question_rows": {qid: {"observed": len(group),
                                "terminal_changes": sum(r["terminal_changes"] for r in group),
                                "decision_changes": sum(r["decision_changed"] for r in group)}
                          for qid, group in by_question.items()},
        "paired_repeats_available_and_bitwise_stable": len(stable),
        "changes_where_registered_repeats_stable": len(verified_stable_changes),
        "terminal_changes": sum(r["terminal_changes"] for r in rows),
        "terminal_opportunities": len(rows) * WIDTH,
        "questions_with_terminal_changes": len({r["question"] for r in term}),
        "label_changes": sum(r["label_changes"] for r in rows),
        "decision_changes": len(changed),
        "questions_with_decision_changes": len({r["question"] for r in changed}),
        "wrong_release_introduced": sum(r["before"]["state"] != "wrong_release"
                                        and r["after"]["state"] == "wrong_release" for r in rows),
        "wrong_release_removed": sum(r["before"]["state"] == "wrong_release"
                                     and r["after"]["state"] != "wrong_release" for r in rows),
        "state_transitions": dict(Counter(r["before"]["state"] + "->" + r["after"]["state"]
                                          for r in rows)),
        "changed_rows": changed,
    }


def stability(a, b):
    return all(endpoint(y) == endpoint(z) for y, z in zip(a["outputs"], b["outputs"]))


def supplementary_direct_comparison(frozen, buckets):
    """Compare complete physical APC pairs by follow-up arm on common anchor blocks."""
    off, reset = buckets["off"], buckets["reset"]
    probes = {arm: [] for arm in ARM_NAMES}
    common = []
    for q in frozen["questions"]:
        block = {}
        for arm in ARM_NAMES:
            block[arm] = [make_row("exploratory_direct_"+arm, q, arm, r, off[coord], reset[coord])
                          for r in range(WIDTH) if (coord := (q["id"],arm,r)) in off and coord in reset]
            probes[arm].extend(block[arm])
        if all(len(block[arm]) == WIDTH for arm in ARM_NAMES):
            common.append(block)

    def newly_wrong(row):
        return row["before"]["state"] != "wrong_release" and row["after"]["state"] == "wrong_release"

    event_specs = {"terminal_change": lambda r: r["terminal_changes"] > 0,
                   "decision_change": lambda r: r["decision_changed"],
                   "new_wrong_release": newly_wrong}
    matrix = {}
    for name, pred in event_specs.items():
        sets = {arm: {batch[arm][0]["question"] for batch in common if any(pred(r) for r in batch[arm])}
                for arm in ARM_NAMES}
        gained = {arm: sets[arm] - sets["anchor"] for arm in ("exact","cyclic","single")}
        matrix[name] = {"anchor_questions": sorted(sets["anchor"]),
                        "additional_question_ids_beyond_anchors": {arm: sorted(ids) for arm,ids in gained.items()},
                        "cyclic_only_additional_ids_vs_single": sorted(gained["cyclic"]-gained["single"]),
                        "single_only_additional_ids_vs_cyclic": sorted(gained["single"]-gained["cyclic"]),
                        "shared_cyclic_single_additional_ids": sorted(gained["cyclic"] & gained["single"])}
    return {"selection": "exploratory post hoc analysis of already-captured same-tuple physical batches",
            "planned_questions": len(frozen["questions"]), "fully_observed_questions": len(common),
            "additional_call_pairs_per_method_per_question": WIDTH,
            "arm_results": {arm: summary_for(rows, 50*WIDTH) for arm,rows in probes.items()},
            "common_block_specific_detections": matrix}


def analysis(frozen, buckets):
    cohorts = defaultdict(list)
    work = {}
    for profile, groups in buckets.items():
        work[profile] = {}
        for arm in ARM_NAMES:
            subset = [g for coord, g in groups.items() if coord[1] == arm]
            work[profile][arm] = {
                "calls": len(subset),
                "prefill_rows": sum(g["prefill_rows"] for g in subset),
                "forward_rows": sum(g["forward_rows"] for g in subset),
                "native_sample_keys": sum(g["native_keys"] for g in subset),
                "walltime_s_instrumented": sum(g["seconds"] for g in subset),
            }
    for q in frozen["questions"]:
        qid, mm = q["id"], q["matched_anchor"]
        off, on = buckets["off"], buckets["reset"]
        for arm in ("anchor", "cyclic"):
            for r in range(WIDTH):
                coord = (qid, arm, r)
                if coord not in off or coord not in on:
                    continue
                repeat = None
                if arm == "anchor" and (qid, "exact", r) in off and (qid, "exact", r) in on:
                    repeat = stability(off[coord], off[qid, "exact", r]) and stability(on[coord], on[qid, "exact", r])
                pair = make_row("jss_apc_off_reset", q, arm, r, off[coord], on[coord], repeat=repeat)
                pair["apc_reset_hit_slots"] = sum(h > 0 for h in on[coord]["hits"])
                pair["apc_reset_cached_tokens_by_slot"] = on[coord]["hits"]
                cohorts[pair["cohort"]].append(pair)
        for mode, groups in buckets.items():
            for r in range(WIDTH):
                original, exact = groups.get((qid, "anchor", r)), groups.get((qid, "exact", r))
                if original is None:
                    continue
                if exact is not None:
                    pair = make_row(f"jss_exact_{mode}", q, "anchor", r, original, exact)
                    cohorts[pair["cohort"]].append(pair)
                for suffix, selected in [("cyc", [groups.get((qid, "cyclic", (r+j) % WIDTH))
                                                    for j in range(WIDTH)]),
                                         ("single", [groups.get((qid, "single", j))
                                                       for j in range(WIDTH)] if r == mm else [])]:
                    if selected and all(s is not None for s in selected):
                        donor = {"outputs": [g["outputs"][j] for j, g in enumerate(selected)]}
                        pair = make_row(f"jss_{suffix}_{mode}", q, "anchor", r, original, donor,
                                        repeat=stability(original, exact) if exact is not None else None)
                        cohorts[pair["cohort"]].append(pair)
    expected = {"jss_apc_off_reset": 500, **{
        f"jss_{arm}_{mode}": 50 if arm == "single" else 250
        for mode in ("off", "reset") for arm in ("exact", "cyc", "single")}}
    tests = {key: summary_for(cohorts[key], n) for key, n in expected.items()}
    common = {}
    for mode in buckets:
        joint = {}
        for arm in ("single", "cyc", "exact"):
            joint[arm] = {r["question"]: r for r in cohorts[f"jss_{arm}_{mode}"]
                          if r["batch"] == next(q["matched_anchor"] for q in frozen["questions"]
                                                if q["id"] == r["question"])}
        ids = sorted(set.intersection(*(set(value) for value in joint.values())))
        common[mode] = {
            "verified_common_questions": ids,
            "methods": {arm: summary_for([rows[q] for q in ids], 50) for arm, rows in joint.items()},
            "cyc_vs_single_by_question": dict(Counter(
                f"{joint['cyc'][qid]['decision_changed']}:{joint['single'][qid]['decision_changed']}"
                for qid in ids)),
        }
    return overall_rows(cohorts), {"tests": tests, "work": work, "common_opportunity": common}


def overall_rows(cohorts):
    return [row for key in sorted(cohorts) for row in cohorts[key]]


def verify_plan(frozen):
    questions = frozen["questions"]
    ids = {q["id"] for q in questions}
    assert_check(len(ids) == len(questions) == 50, "roster is not 50 distinct questions")
    assert_check(Counter(q["matched_anchor"] for q in questions) == {r: 10 for r in range(WIDTH)},
                 "common opportunity anchors are not balanced")
    for q in questions:
        groups = q["groups"]
        assert_check(set(groups) == set(ARM_NAMES) and all(len(v) == WIDTH for v in groups.values()),
                     "missing frozen width-five arm")
        anchors = [g["seeds"] for g in groups["anchor"]]
        cycles = [g["seeds"] for g in groups["cyclic"]]
        singles = [g["seeds"] for g in groups["single"]]
        assert_check(groups["exact"] == groups["anchor"], "exact replay moved its seed tuple or prompt")
        anchor_seeds = {x for row in anchors for x in row}
        assert_check(len(anchor_seeds) == WIDTH**2, "anchor array contains a seed alias")
        for r in range(WIDTH):
            assert_check(cycles[r] == [anchors[(r-j) % WIDTH][j] for j in range(WIDTH)],
                         "cyclic donor routing mismatch")
            retained = anchors[q["matched_anchor"]][r]
            assert_check(singles[r][r] == retained and set(singles[r]) & anchor_seeds == {retained},
                         "single-target donor must reuse exactly the target's tape")
        assert_check(len({x for row in singles for x in row}) == WIDTH**2,
                     "single-target donors share non-target seeds")
        assert_check(len({row["prompt_hex"] for arr in groups.values() for row in arr}) == 1,
                     "paired groups changed the prompt")
        assert_check({tuple(x) for x in q["order"]} ==
                     {(arm, r) for arm in ARM_NAMES for r in range(WIDTH)},
                     "incomplete frozen schedule")


def main(args):
    frozen = read(args.freeze)
    verify_plan(frozen)
    plan_hash = sha(args.freeze)
    parse, parse_sha = numeric_scorer()
    assert_check(parse_sha == frozen["nondata_hashes"]["source_scorer"], "frozen scorer digest changed")
    buckets = {mode: {} for mode in ("off", "reset")}
    issues = []
    for chunk in frozen["profile_order"]:
        qs = frozen["questions"][slice(*chunk["range"])]
        expected = {(q["id"], arm, r): q["groups"][arm][r] for q in qs for arm, r in q["order"]}
        for mode in chunk["profiles"]:
            shard = args.captures / f"{mode}-{chunk['chunk']}.jsonl"
            groups, errors = parse_shard(shard, expected, mode, chunk["chunk"], plan_hash, parse)
            assert_check(not set(groups).intersection(buckets[mode]), "duplicate shard groups")
            buckets[mode].update(groups)
            issues.extend(errors)
    rows, report = analysis(frozen, buckets)
    report.update(freeze_sha256=plan_hash, issues=issues,
                  verified_groups={k: len(v) for k, v in buckets.items()},
                  planned_groups_per_profile=1000,
                  exploratory_direct_apc_retest=supplementary_direct_comparison(frozen, buckets),
                  not_reported_as_equal="missing or failed attestation groups remain unknown")
    args.output.mkdir(parents=True, exist_ok=True)
    unique_write(args.output / "summary.json", report)
    with (args.output / "pairs.jsonl").open("x", encoding="utf8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({k: {m: v[m] for m in ("observed", "planned", "decision_changes", "terminal_changes")}
                     for k,v in report["tests"].items()}, indent=2), flush=True)
    print(f"Groups verified {report['verified_groups']}, issues {len(issues)}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    for arg in ("freeze", "captures", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    main(parser.parse_args())
