"""Execute the fixed targeted reproduction rule bound in the experiment plan."""
from argparse import ArgumentParser
from datetime import datetime
from hashlib import sha256
from itertools import combinations, product
import json
import os
from pathlib import Path

from analyze_apc50 import check_group, decide, endpoint
from run_apc50 import LEGACY_PATH, MODEL_FILES, PROFILE, WIDTH, probe_module, read, sha, unique_write


def pick(rows):
    stable = sorted((r for r in rows if r["cohort"] == "jss_apc_off_reset"
                    and r["arm"] == "anchor" and r["repeat_terminal_stability"] is True
                    and r["apc_reset_hit_slots"] > 0), key=lambda r: (r["question"], r["batch"]))
    shifts = [r for r in stable if r["decision_changed"]]
    first_wrong = [r for r in shifts if r["after"]["state"] == "wrong_release"
                   and r["before"]["state"] != "wrong_release"]
    selected = [(first_wrong[0] if first_wrong else shifts[0],
                 "first_stable_new_wrong_release" if first_wrong else "first_stable_decision_change")] if shifts else []
    unchanged = [r for r in stable if not r["decision_changed"]]
    if unchanged:
        earliest = unchanged[0]
        if selected:
            other_questions = [r for r in unchanged if r["question"] != selected[0][0]["question"]]
            if other_questions:
                earliest = other_questions[0]
        selected.append((earliest, "first_stable_unchanged_control"))
    return selected


def minimum_fixed_labels(before, after, gold):
    def vote(labels):
        return decide([{"parsed": x} for x in labels], gold)["answer"]

    changed = [j for j in range(WIDTH) if before[j] != after[j]]
    goal = vote(after)
    for count in range(len(changed) + 1):
        for pinned in combinations(changed, count):
            choices = [(after[j],) if j in pinned or before[j] == after[j] else (before[j], after[j])
                       for j in range(WIDTH)]
            if all(vote(labels) == goal for labels in product(*choices)):
                return pinned
    raise RuntimeError("could not find minimum certificate")


def freeze(args):
    prior = read(args.main_freeze)
    cases = []
    qmap = {q["id"]:q for q in prior["questions"]}
    rows = [json.loads(line) for line in args.pairs.read_text().splitlines()]
    for i, (row, reason) in enumerate(pick(rows)):
        selected = {"shared": [1, 2, 3, 4], "isolated": []}
        predictions = {}
        if row["decision_changed"]:
            first = next(j for j, (x,z) in enumerate(zip(row["x"], row["z"])) if x != z)
            cert = minimum_fixed_labels(row["x"], row["z"], row["gold"])
            if len(cert) == 1 and first > 0 and cert[0] > 0 and first != cert[0]:
                selected.update(first_change=[first], certificate=list(cert))
            for arm, hits in selected.items():
                if arm in {"first_change", "certificate"}:
                    labels = [row["z"][j] if j in hits else row["x"][j] for j in range(WIDTH)]
                    predictions[arm] = {"labels": labels, "vote": decide([{"parsed": x} for x in labels], row["gold"])}
        order = list(selected)
        if i % 2:
            order = order[::-1]
        q = qmap[row["question"]]
        cases.append({"row": row, "reason": reason, "exposures": selected, "order": order + order[::-1],
                      "spec": q["groups"]["anchor"][row["batch"]], "mixture_predictions": predictions,
                      "limits": "additional single-slot arms only when both selectors are distinct realizable nonzero stages"})
    frozen = {
        "created_at": datetime.now().astimezone().isoformat(),
        "schema": "jss-apc-salt-replay-v1",
        "main_freeze_sha256": sha(args.main_freeze),
        "pairs_sha256": sha(args.pairs),
        "source_sha256": sha(Path(__file__)),
        "selection_rule": prior["recheck_rule"],
        "positive_case_status": "selected" if any(c["row"]["decision_changed"] for c in cases) else "not applicable: no A/B-shift candidate with verified native exposure and exact anchors",
        "cases": cases,
    }
    unique_write(args.output, frozen)
    print(f"Targeted cases: {[(c['row']['question'], c['row']['batch'], c['reason']) for c in cases]}", flush=True)


class NamespaceAdapter:
    def __init__(self, engine, hit_slots, prompt_ids):
        self.engine = engine
        self.hit_slots = set(hit_slots)
        self.prompt_ids = prompt_ids

    def add_request(self, rid, prompt, params):
        slot = int(rid.rsplit(":", 1)[-1])
        salt = "jss-fivefromone-shared" if slot == 0 or slot in self.hit_slots else f"jss-slot-{slot}"
        return self.engine.add_request(rid, {"prompt": prompt, "cache_salt": salt}, params)

    def step(self):
        results = self.engine.step()
        for item in results:
            if item.prompt_token_ids is not None:
                data = json.dumps(list(map(int, item.prompt_token_ids)), separators=(",", ":")).encode()
                value = sha256(data).hexdigest()
                if self.prompt_ids.setdefault(item.request_id, value) != value:
                    raise RuntimeError("normalized prompt changed during the group")
        return results

    def __getattr__(self, name):
        return getattr(self.engine, name)


def launch(args):
    plan = read(args.freeze)
    if not plan["cases"]:
        print("No verified candidate or stable control qualifies for salt reruns.")
        return
    assert sha(Path(__file__)) == plan["source_sha256"]
    assert {k: sha(args.model / k) for k in MODEL_FILES} == MODEL_FILES
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "VLLM_NO_USAGE_STATS", "VLLM_METAL_NATIVE_SAMPLING"):
        assert os.getenv(key) == "1"
    assert os.getenv("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
    from vllm import LLM, SamplingParams
    from vllm.platforms import current_platform
    import mlx.core as mx
    from importlib.metadata import version
    assert {k:version(k) for k in PROFILE} == PROFILE
    assert type(current_platform).__name__ == "MetalPlatform" and mx.default_device() == mx.gpu
    legacy = probe_module(args.paper)
    parse, _ = legacy.numeric_scorer(args.paper)
    with args.output.open("x", encoding="utf8", buffering=1) as stream:
        trace = legacy.install_trace(stream)
        llm = LLM(model=str(args.model), tokenizer=str(args.model), enforce_eager=True,
                  async_scheduling=False, enable_prefix_caching=True, max_num_seqs=WIDTH,
                  max_num_batched_tokens=2048, max_model_len=1024, gpu_memory_utilization=0.3)
        engine = llm.llm_engine
        cfg = engine.vllm_config.cache_config
        assert cfg.enable_prefix_caching is True
        trace({"kind": "meta", "plan_sha": sha(args.freeze), "active_apc": True,
               "block_size": cfg.block_size, "platform": type(current_platform).__name__})
        for case in plan["cases"]:
            q = {"id": case["row"]["question"]}
            for r, mode in enumerate(case["order"]):
                assert engine.reset_prefix_cache() is True
                prompt_ids = {}
                api = NamespaceAdapter(engine, case["exposures"][mode], prompt_ids)
                legacy.perform(api, case["spec"], SamplingParams, trace, parse, q, f"salt-{r}",
                               exposure=mode, reset_before=True)
                assert len(prompt_ids) == WIDTH
                trace({"kind": "normalized_prompt_hash", "value": prompt_ids})
            print(f"COMPLETE SALT {q['id']}", flush=True)


def verify(args):
    plan = read(args.freeze)
    assert sha(Path(__file__)) == plan["source_sha256"]
    parse, _ = probe_module(args.paper).numeric_scorer(args.paper)
    summaries = []
    with args.capture.open(encoding="utf8") as stream:
        meta = json.loads(next(stream))
        assert meta["kind"] == "meta" and meta["plan_sha"] == sha(args.freeze)
        assert meta["platform"] == "MetalPlatform" and meta["active_apc"] is True
        for case in plan["cases"]:
            row, runs, normalized = case["row"], {}, set()
            for r, mode in enumerate(case["order"]):
                begin, steps = json.loads(next(stream)), []
                assert (begin["question_id"], begin["batch"], begin["arm"]) == (
                    row["question"], row["batch"], f"salt-{r}")
                for line in stream:
                    rec = json.loads(line)
                    if rec["kind"] == "end":
                        break
                    assert rec["kind"] == "paged_step"
                    steps.append(rec)
                obs = check_group(begin, steps, rec, case["spec"], parse, mode, meta["block_size"])
                actual_hits = [j for j, h in enumerate(obs["hits"]) if h]
                assert actual_hits == case["exposures"][mode], (mode, actual_hits, case["exposures"])
                prompt = json.loads(next(stream))
                assert prompt["kind"] == "normalized_prompt_hash"
                assert set(prompt["value"]) == {r["external_id"] for r in begin["requests"]}
                normalized.update(prompt["value"].values())
                runs.setdefault(mode, []).append(obs)
            assert len(normalized) == 1
            sides = {}
            for mode, (a,b) in runs.items():
                side_labels = [x["parsed"] for x in a["outputs"]]
                sides[mode] = {
                    "same_path_repeat": all(endpoint(y) == endpoint(z) for y,z in zip(a["outputs"], b["outputs"])),
                    "labels": side_labels, "state": decide(a["outputs"], row["gold"]),
                    "hits_by_slot": a["hits"], "prefill_rows": a["prefill_rows"],
                    "forward_rows": a["forward_rows"],
                }
            stable = all(s["same_path_repeat"] for s in sides.values())
            shared_repro = sides["shared"]["labels"] == row["z"]
            isolated_repro = sides["isolated"]["labels"] == row["x"]
            probe_summary = {}
            for arm, prediction in case["mixture_predictions"].items():
                probe_summary[arm] = {"same_labels_as_prediction": sides[arm]["labels"] == prediction["labels"],
                                      "same_decision_as_prediction": sides[arm]["state"]["answer"] == prediction["vote"]["answer"]}
            summaries.append({"reason": case["reason"], "question": row["question"], "batch": row["batch"],
                              "arm_repetitions": 2, "stable": stable,
                              "shared_label_reproduction": shared_repro, "isolated_label_reproduction": isolated_repro,
                              "recovered_old_decision": (
                                   stable and shared_repro and sides["isolated"]["state"]["answer"] == row["before"]["answer"]),
                              "case_supported_exact": stable and shared_repro and isolated_repro,
                              "predictions": probe_summary, "views": sides})
        assert not stream.read().strip(), "unexpected trailing records"
    result = {"source_capture_sha256": sha(args.capture), "followup_freeze_sha256": sha(args.freeze),
              "positive_case_status": plan["positive_case_status"], "cases": summaries}
    unique_write(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser()
    sub = parser.add_subparsers(dest="verb", required=True)
    p = sub.add_parser("freeze")
    for arg in ("main-freeze", "pairs", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p = sub.add_parser("capture")
    for arg in ("paper", "model", "freeze", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p = sub.add_parser("verify")
    for arg in ("paper", "freeze", "capture", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    {"freeze":freeze, "capture":launch, "verify":verify}[args.verb](args)
