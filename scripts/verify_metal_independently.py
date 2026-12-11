#!/usr/bin/env python3
"""Reconstruct primary vLLM-Metal contrasts directly from native JSONL."""
import argparse
from collections import Counter
from contextlib import nullcontext
from decimal import Decimal
from gzip import open as gzip_open
from hashlib import blake2b, sha256
import json
from pathlib import Path
import re
import runpy

PROFILE_NAMES = ("off", "reset")
ARMS = ("anchor", "cyclic", "exact", "single")
WIDTH = 5


def require(condition, explanation):
    if not condition:
        raise ValueError(str(explanation))


def key_for(seed, position):
    digest = blake2b(f"vllm-metal-seed:{seed}:{position}".encode(), digest_size=8).digest()
    return [int.from_bytes(digest[4:], "little"), int.from_bytes(digest[:4], "little")]


def scorer(path):
    scope = runpy.run_path(str(path))
    pattern = re.compile(r"Final: (" + scope["EXACT_NUMBER"] + r")")

    def parse(endpoint):
        lane = {"terminal": endpoint["endpoint"], "text_hex": endpoint["text"].encode().hex()}
        status, label, _ = scope["parse_line"](lane, pattern, "Final:", "any")
        return status, label

    return parse


def coords(item):
    return item["question_id"], item["arm"], item["batch"]


def read_capture(path, profile, freeze_sha, parse):
    opener = gzip_open if path.suffix == ".gz" else open
    groups, exposure, coverage = {}, Counter(), Counter()
    issued_ids = set()
    order = []
    active = None
    with opener(path, "rt", encoding="utf-8") as handle:
        meta = json.loads(handle.readline())
        require(meta["kind"] == "meta" and meta["plan_sha"] == freeze_sha, (profile, "metadata"))
        require(meta["active_apc"] is (profile == "reset"), (profile, "cache flag"))
        block = meta["block_size"]
        require(isinstance(block, int) and block > 0, (profile, "block size", block))
        for line, payload in enumerate(handle, 2):
            entry = json.loads(payload)
            kind = entry["kind"]
            where = (profile, line)
            if kind == "begin":
                require(active is None and coords(entry) not in groups, where)
                order.append(coords(entry))
                require(entry["exposure"] == profile and entry["reset_before"] is (profile == "reset"), where)
                active = entry
                requests = {r["internal_id"]: r for r in entry["requests"]}
                require(len(requests) == WIDTH and len({r["seed"] for r in requests.values()}) == WIDTH, where)
                require([r["slot"] for r in entry["requests"]] == list(range(WIDTH)), where)
                require(not issued_ids.intersection(requests), where)
                issued_ids.update(requests)
                tokens = {request: [] for request in requests}
                prefill = {}
                admissions = []
                physical_decode = 0
                decoded_rows = 0
            elif kind == "paged_step":
                require(active is not None, where)
                packed = entry["packed"]
                scheduled = entry["num_scheduled_tokens"]
                require(len(set(packed)) == len(packed) and set(packed) == set(scheduled) <= requests.keys(), where)
                boundaries = entry["cu_seqlens"]
                require(len(boundaries) == len(packed) + 1 and boundaries[0] == 0, where)
                require([b-a for a,b in zip(boundaries,boundaries[1:])] == [scheduled[r] for r in packed], where)
                newly_admitted = entry["new_request_prefix_counts"]
                if newly_admitted:
                    admissions.extend(newly_admitted)
                    require(not prefill, where)
                    require(newly_admitted.keys() == entry["prefill"].keys() == requests.keys(), where)
                    for request, triple in entry["prefill"].items():
                        start, forwarded, total = triple
                        slot = requests[request]["slot"]
                        expected = (total - 1) // block * block if profile == "reset" and slot != 0 else 0
                        require(start == newly_admitted[request] == expected and total == start + forwarded, where)
                        require(forwarded == scheduled[request] and forwarded > 0, where)
                        prefill[request] = triple
                sampled_this_step = set()
                decode_count = 0
                for event in entry["samples"]:
                    request, seed, position = event["request_id"], event["seed"], event["position"]
                    require(request in packed and request not in sampled_this_step, where)
                    sampled_this_step.add(request)
                    require(seed == requests[request]["seed"] and position == len(tokens[request]), where)
                    require(event["phase"] == ("prefill" if position == 0 else "decode"), where)
                    require(event["key_u32"] == key_for(seed, position), where)
                    tokens[request].append(event["token_id"])
                    decode_count += (position > 0)
                decoded_rows += decode_count
                physical_decode += (decode_count == WIDTH)
            elif kind == "end":
                require(active is not None and coords(entry) == coords(active), where)
                require(tuple(admissions) == tuple(requests) and physical_decode > 0, where)
                outputs = entry["outputs"]
                require([o["slot"] for o in outputs] == list(range(WIDTH)), where)
                for out in outputs:
                    req = out["internal_id"]
                    require(all(out[field] == requests[req][field] for field in ("slot", "seed", "external_id")), where)
                    require(out["token_ids"] == tokens[req] and len(tokens[req]) >= 2, where)
                    require(out["endpoint"] in ("answer_line", "eog", "cap"), where)
                    require(parse(out) == (out["parse_status"], out["parsed"]), where)
                    start, _, total = prefill[req]
                    require(out["prompt_tokens"] == total, where)
                    require(out["num_cached_tokens"] in (None, start), where)
                    exposure[start] += 1
                    coverage[out["endpoint"]] += 1
                    coverage["parse_invalid"] += (out["parsed"] is None)
                entry["prompt_sha256"] = active["prompt_sha256"]
                entry["decode_rows"] = decoded_rows
                entry["prefill_rows"] = sum(t[1] for t in prefill.values())
                groups[coords(entry)] = entry
                coverage["batches"] += 1
                coverage["outputs"] += len(outputs)
                coverage["keys"] += sum(len(t) for t in tokens.values())
                active = None
            else:
                raise ValueError(f"Unexpected type: {kind} at {where}")
    require(active is None, (profile, "partial active batch"))
    return groups, {"coverage": dict(coverage), "prefix_rows_histogram": dict(sorted(exposure.items()))}, order


def seed_tuple(group):
    return tuple(o["seed"] for o in group["outputs"])


def output_tuple(group):
    return group["outputs"]


def decision(outputs):
    labels = [v["parsed"] for v in outputs]
    if any(v is None for v in labels):
        return ("format_abstain", None)
    votes = Counter(map(Decimal, labels))
    winners = [str(v) for v in votes if votes[v] >= 3]
    return ("release", winners[0]) if winners else ("no_majority", None)


def equal_terminal(a, b):
    return all(a[key] == b[key] for key in ("token_ids", "endpoint", "text"))


def compare_rows(x, z, *, gold=None):
    require(len(x) == len(z), "Different widths")
    deltas = Counter(slot_comparisons=len(x), terminal_changes=0, parsed_changes=0)
    for a,b in zip(x,z,strict=True):
        require(a["seed"] == b["seed"] and a["slot"] == b["slot"], "Changed subject")
        deltas["terminal_changes"] += not equal_terminal(a,b)
        deltas["parsed_changes"] += a["parsed"] != b["parsed"]
    if len(x) == WIDTH:
        before, after = decision(x), decision(z)
        deltas["vote_comparisons"] = 1
        deltas["release_changes"] = before[1] != after[1]
        deltas["state_changes"] = before != after
        if gold is not None:
            for direction, d in (("before",before),("after",after)):
                if d[1] is None:
                    outcome = d[0]
                else:
                    outcome = "correct_release" if Decimal(d[1]) == Decimal(gold) else "wrong_release"
                deltas[f"{direction}_{outcome}"] += 1
            deltas["new_wrong_release"] = (
                after[1] is not None and Decimal(after[1]) != Decimal(gold)
                and (before[1] is None or Decimal(before[1]) == Decimal(gold))
            )
    return deltas


def summaries(captures, question_specs):
    golds = {q["id"]:q["gold"] for q in question_specs}
    matched = {q["id"]:q["matched_anchor"] for q in question_specs}
    ids = sorted({q for q,_,_ in captures["off"]})
    expected = {(q, arm, rank) for q in ids for arm in ARMS for rank in range(WIDTH)}
    require(all(set(groups) == expected for groups in captures.values()), "Missing or unexpected registered groups")
    require(set(ids) == set(golds), "Captured and frozen question sets differ")
    by_id = {}
    all_summaries = {}
    for q in ids:
        contrasts = {}
        inputs = {}
        for profile, groups in captures.items():
            prompts = {groups[k]["prompt_sha256"] for k in expected if k[0] == q}
            require(len(prompts) == 1, (q, profile, "prompt identity"))
            inputs[profile] = (prompts, {k: seed_tuple(groups[k]) for k in expected if k[0] == q})
            original = [groups[q,"anchor",i] for i in range(WIDTH)]
            remixed = [groups[q,"cyclic",i] for i in range(WIDTH)]
            exact = [groups[q,"exact",i] for i in range(WIDTH)]
            single = [groups[q,"single",i] for i in range(WIDTH)]
            initial_set = set().union(*(set(seed_tuple(x)) for x in original))
            donor_set = set().union(*(set(seed_tuple(x)) for x in remixed))
            require(len(initial_set) == WIDTH**2 and initial_set == donor_set, (q, profile, "donor seed identities"))
            single_alignment = []
            for i, orig in enumerate(original):
                v = output_tuple(orig)
                aligned = [output_tuple(remixed[(i+j)%WIDTH])[j] for j in range(WIDTH)]
                original_ref = [output_tuple(original[(i-j)%WIDTH])[j] for j in range(WIDTH)]
                anchor_slot = seed_tuple(original[matched[q]])[i]
                require(seed_tuple(single[i])[i] == anchor_slot
                        and set(seed_tuple(single[i])).intersection(initial_set) == {anchor_slot},
                        (q,"single fresh companions"))
                single_alignment.append(output_tuple(single[i])[i])
                tests = {
                    "cycle_forward": compare_rows(v,aligned),
                    "cycle_reverse": compare_rows(output_tuple(remixed[i]),original_ref),
                    "exact": compare_rows(v,output_tuple(exact[i])),
                }
                for method, result in tests.items():
                    contrasts.setdefault(f"{profile}:{method}",Counter()).update(result)
            rank = matched[q]
            chosen = output_tuple(original[rank])
            chosen_cycle = [output_tuple(remixed[(rank+j)%WIDTH])[j] for j in range(WIDTH)]
            for method, reference in {
                "single_matched_anchor": single_alignment,
                "cycle_matched_anchor": chosen_cycle,
                "exact_matched_anchor": output_tuple(exact[rank]),
            }.items():
                contrasts[f"{profile}:{method}"] = compare_rows(chosen,reference)
            for arm in ARMS:
                work = Counter(prefill_rows=0, decode_rows=0, calls=WIDTH)
                for i in range(WIDTH):
                    item=groups[q,arm,i]
                    for quantity in ("prefill_rows", "decode_rows"):
                        work[quantity]+=item[quantity]
                contrasts[f"{profile}:work:{arm}"]=work
        require(inputs["off"] == inputs["reset"], (q,"policy input equality"))
        for arm in ("anchor","cyclic","exact","single"):
            for i in range(WIDTH):
                result = compare_rows(output_tuple(captures["off"][q,arm,i]),
                                      output_tuple(captures["reset"][q,arm,i]),gold=golds[q])
                contrasts.setdefault(f"off_to_reset:{arm}",Counter()).update(result)
        by_id[q] = {method: dict(values) for method,values in contrasts.items()}
        for method,values in contrasts.items():
            all_summaries.setdefault(method, Counter()).update(values)
    return {"questions": len(ids), "totals": {method:dict(values) for method,values in all_summaries.items()},
            "by_question": by_id}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--scorer", type=Path, required=True)
    cli.add_argument("--off", type=Path, required=True, action="append")
    cli.add_argument("--reset", type=Path, required=True, action="append")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    plan_bytes = args.plan.read_bytes()
    frozen = json.loads(plan_bytes)
    question_specs = frozen["questions"]
    require(len({q["id"] for q in question_specs}) == len(question_specs) == 50, "Expected 50 distinct frozen questions")
    verified, capture_info = {}, {}
    for profile in PROFILE_NAMES:
        paths = getattr(args,profile)
        require(len(paths)==len(frozen["profile_order"]), (profile,"shard count"))
        verified[profile], capture_info[profile] = {}, []
        for path, chunk in zip(paths,frozen["profile_order"],strict=True):
            groups, info, order = read_capture(path, profile, sha256(plan_bytes).hexdigest(), scorer(args.scorer))
            planned = []
            for question in question_specs[slice(*chunk["range"])]:
                for arm, rank in question["order"]:
                    key = (question["id"],arm,rank)
                    plan_group = question["groups"][arm][rank]
                    expected = tuple(int(x,16) for x in plan_group["seeds"])
                    require(key in groups and seed_tuple(groups[key]) == expected,(key,"frozen seeds"))
                    require(groups[key]["prompt_sha256"] == sha256(bytes.fromhex(plan_group["prompt_hex"])).hexdigest(),
                            (key,"frozen prompt"))
                    planned.append(key)
            require(planned == order, (profile,"run deviated from frozen call order"))
            require(not set(verified[profile]).intersection(groups), (profile,"duplicate shard"))
            verified[profile].update(groups)
            capture_info[profile].append(info)
    result = {"capture_checks":capture_info, **summaries(verified,question_specs)}
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    stream = args.out.open("x", encoding="utf-8") if args.out else nullcontext()
    with stream as output:
        if output:
            output.write(text)
        else:
            print(text,end="")


if __name__ == "__main__":
    main()
