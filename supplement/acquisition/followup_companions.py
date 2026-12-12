"""Targeted native reruns of observed within-profile strict-voter changes."""
from argparse import ArgumentParser
from datetime import datetime
from importlib.metadata import version
import json
from pathlib import Path
import os

from analyze_apc50 import decide, endpoint, parse_shard
from run_apc50 import LEGACY_PATH, MODEL_FILES, PROFILE, SCORER_PATH, WIDTH, probe_module, read, seed_hex, sha, unique_write


def is_new_wrong_release(row):
    return row["before"]["state"] != "wrong_release" and row["after"]["state"] == "wrong_release"


def select_cases(pairs):
    cases = {}
    for method in ("cyc", "single"):
        eligible = [row for row in pairs if row["cohort"] in {f"jss_{method}_off", f"jss_{method}_reset"}
                    and row["decision_changed"] and row["repeat_terminal_stability"] is True]
        ordered = sorted(eligible, key=lambda row: (not is_new_wrong_release(row), row["question"],
                                                   row["batch"], row["cohort"]))
        if not ordered:
            continue
        row = ordered[0]
        profile = row["cohort"].rsplit("_", 1)[-1]
        key = (profile, row["question"], row["batch"])
        cases.setdefault(key, {})[method] = row
    return cases


def case_plan(q, profile, r, candidates, primary_pairs):
    registered = q["groups"]
    anchors = registered["anchor"]
    same_anchor = q["matched_anchor"] == r
    if same_anchor:
        single = registered["single"]
    else:
        anchor_seeds = anchors[r]["seeds"]
        single = [{"batch": j, "prompt_hex": anchors[r]["prompt_hex"],
                   "seeds": [anchor_seeds[k] if j == k else
                             seed_hex("targeted-single-v1", q["id"], profile, r, j, k)
                             for k in range(WIDTH)]} for j in range(WIDTH)]
        original_seeds = {value for row in anchors for value in row["seeds"]}
        assert len({value for row in single for value in row["seeds"]}) == WIDTH**2
        assert all(set(row["seeds"]) & original_seeds == {anchor_seeds[j]} for j,row in enumerate(single))
    cycle = [registered["cyclic"][(r+j) % WIDTH] for j in range(WIDTH)]
    calls = [dict(arm=f"target-{r}-anchor", spec=anchors[r])]
    for j, (single_spec, cycle_spec) in enumerate(zip(single, cycle)):
        donors = [dict(arm=f"target-{r}-single", spec=single_spec), dict(arm=f"target-{r}-cyc", spec=cycle_spec)]
        calls.extend(donors if (r+j) % 2 else donors[::-1])
    calls.append(dict(arm=f"target-{r}-exact", spec=registered["exact"][r]))
    registered_pairs = {method: row for method in ("cyc", "single") if (row := primary_pairs.get(
        (f"jss_{method}_{profile}", q["id"], r))) is not None}
    return {"question_id": q["id"], "profile": profile, "batch": r, "gold": q["gold"],
            "selection_methods": sorted(candidates), "recorded_primary_pairs": registered_pairs,
            "single_tape_source": "registered_matched_anchor" if same_anchor else "targeted_fresh_companions",
            "calls": calls}


def freeze(args):
    prior, status = read(args.main_freeze), read(args.main_summary)
    assert status["freeze_sha256"] == sha(args.main_freeze)
    assert status["verified_groups"] == {"off": 1000, "reset": 1000}
    with args.pairs.open() as stream:
        rows = [json.loads(line) for line in stream]
    pairs = {(r["cohort"], r["question"], r["batch"]): r for r in rows}
    assert len(pairs) == len(rows)
    questions = {q["id"]: q for q in prior["questions"]}
    selected = [case_plan(questions[qid], profile, r, candidates, pairs)
                for (profile,qid,r),candidates in sorted(select_cases(rows).items())]
    unique_write(args.output, {
        "schema": "jss-targeted-companion-rerun-v1", "created_at": datetime.now().astimezone().isoformat(),
        "primary_freeze_sha256": sha(args.main_freeze), "primary_summary_sha256": sha(args.main_summary),
        "primary_pairs_sha256": sha(args.pairs), "runner_sha256": sha(Path(__file__)),
        "provider_hashes": prior["nondata_hashes"], "uses_primary_observed_outcomes": True,
        "rule": "Per method, select one exact-stable strict decision change, prioritizing introduced wrong release, then question ID, batch, and profile. Rerun exact and both five-call donor designs in that profile.",
        "cases": selected,
    })
    print([(c["profile"],c["question_id"],c["batch"],c["selection_methods"]) for c in selected], flush=True)


def load_bound(args):
    plan = read(args.freeze)
    assert plan["runner_sha256"] == sha(Path(__file__))
    assert plan["provider_hashes"]["legacy_instrumentation"] == sha(args.paper / LEGACY_PATH)
    assert plan["provider_hashes"]["source_scorer"] == sha(args.paper / SCORER_PATH)
    return plan, [case for case in plan["cases"] if case["profile"] == args.profile]


def capture(args):
    _, cases = load_bound(args)
    if not cases:
        print(f"No eligible case in {args.profile}", flush=True)
        return
    assert {k: sha(args.model / k) for k in MODEL_FILES} == MODEL_FILES
    assert {k: version(k) for k in PROFILE} == PROFILE
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "VLLM_NO_USAGE_STATS", "VLLM_METAL_NATIVE_SAMPLING"):
        assert os.getenv(key) == "1", key
    assert os.getenv("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
    from vllm import LLM, SamplingParams
    from vllm.platforms import current_platform
    import mlx.core as mx

    assert type(current_platform).__name__ == "MetalPlatform" and mx.default_device() == mx.gpu
    active_apc = args.profile == "reset"
    legacy = probe_module(args.paper)
    parse, _ = legacy.numeric_scorer(args.paper)
    with args.output.open("x", encoding="utf8", buffering=1) as stream:
        trace = legacy.install_trace(stream)
        llm = LLM(model=str(args.model), tokenizer=str(args.model), enforce_eager=True,
                  async_scheduling=False, enable_prefix_caching=active_apc, max_num_seqs=WIDTH,
                  max_num_batched_tokens=2048, max_model_len=1024, gpu_memory_utilization=0.3)
        engine = llm.llm_engine
        cfg = engine.vllm_config.cache_config
        assert cfg.enable_prefix_caching is active_apc
        trace({"kind": "meta", "plan_sha": sha(args.freeze), "active_apc": active_apc,
               "exposure": args.profile, "chunk": 0, "block_size": cfg.block_size,
               "platform": type(current_platform).__name__})
        for case in cases:
            q = {"id": case["question_id"]}
            for call in case["calls"]:
                if active_apc:
                    assert engine.reset_prefix_cache() is True
                legacy.perform(engine, call["spec"], SamplingParams, trace, parse, q, call["arm"],
                               exposure=args.profile, reset_before=active_apc)
            print(f"COMPLETE COMPANIONS {args.profile} {q['id']} {case['batch']}", flush=True)


def adjudicate(case, verified):
    qid, r, gold = case["question_id"], case["batch"], case["gold"]
    missing = [(c["arm"],c["spec"]["batch"]) for c in case["calls"]
               if (qid,c["arm"],c["spec"]["batch"]) not in verified]
    report = {"question": qid, "batch": r, "profile": case["profile"], "gold": gold,
              "selection_methods": case["selection_methods"], "missing_groups": missing,
              "single_tape_source": case["single_tape_source"]}
    if missing:
        return report | {"status": "UNKNOWN"}
    a = verified[qid,f"target-{r}-anchor",r]["outputs"]
    repeated = verified[qid,f"target-{r}-exact",r]["outputs"]
    same_path_stable = all(endpoint(x) == endpoint(z) for x,z in zip(a,repeated))
    state = decide(a,gold)
    labels_before = [o["parsed"] for o in a]
    comparisons = {}
    for method, indices in {"cyc": [(r+j)%WIDTH for j in range(WIDTH)], "single": range(WIDTH)}.items():
        donors = [verified[qid,f"target-{r}-{method}",index] for index in indices]
        z = [row["outputs"][j] for j,row in enumerate(donors)]
        assert [o["seed"] for o in a] == [o["seed"] for o in z]
        primary = case["recorded_primary_pairs"].get(method)
        vote = decide(z,gold)
        labels_after = [o["parsed"] for o in z]
        comparisons[method] = {
            "calls": len(donors), "model_forward_rows": sum(o["forward_rows"] for o in donors),
            "labels_after": labels_after, "decision_after": vote,
            "decision_changed": vote["answer"] != state["answer"],
            "terminal_changed_slots": [j for j,(x,y) in enumerate(zip(a,z)) if endpoint(x) != endpoint(y)],
            "primary_labels_reproduced": (primary["x"] == labels_before and primary["z"] == labels_after
                                           if primary else None),
            "primary_decision_pair_reproduced": (primary["before"] == state and primary["after"] == vote
                                                  if primary else None),
        }
    return report | {"status": "verified", "exact_same_path_stable": same_path_stable,
                     "labels_before": labels_before, "decision_before": state, "comparisons": comparisons}


def verify(args):
    _, cases = load_bound(args)
    parse, _ = probe_module(args.paper).numeric_scorer(args.paper)
    # Ordinal captures are shared per profile. A repeated question/coordinate is invalid.
    expected = {(case["question_id"],c["arm"],c["spec"]["batch"]):c["spec"] for case in cases for c in case["calls"]}
    assert len(expected) == sum(len(c["calls"]) for c in cases), "group identities collide"
    groups, issues = parse_shard(args.capture, expected, args.profile, 0, sha(args.freeze), parse) if cases else ({},[])
    report = {"profile": args.profile, "followup_freeze_sha256": sha(args.freeze), "issues": issues,
              "expected_groups": len(expected), "verified_groups": len(groups),
              "capture_sha256": sha(args.capture) if args.capture.is_file() else None,
              "cases": [adjudicate(case, groups) for case in cases]}
    unique_write(args.output, report)
    print(json.dumps(report, indent=2), flush=True)
    if issues or len(groups) != len(expected):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = ArgumentParser()
    commands = parser.add_subparsers(dest="verb", required=True)
    p = commands.add_parser("freeze")
    for name in ("main-freeze", "main-summary", "pairs", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    for verb, artifact in (("capture", "model"), ("verify", "capture")):
        p = commands.add_parser(verb)
        for name in ("paper", "freeze", artifact, "output"):
            p.add_argument("--"+name, type=Path, required=True)
        p.add_argument("--profile", choices=("off", "reset"), required=True)
    args = parser.parse_args()
    {"freeze": freeze, "capture": capture, "verify": verify}[args.verb](args)
