#!/usr/bin/env python3
"""Trace native seeded vLLM-Metal draws and complete GSM8K endpoint decisions."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import runpy
import time

WIDTH = 5
CAP = 192
POSITIONS = (6, 18, 30)
ARM_ORDERS = (("warm", "cold"), ("cold", "warm"), ("warm", "cold"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def numeric_scorer(paper):
    score = paper / "02_复现/原始实验记录/实验05_GSM8K正式验证/score_natural.py"
    module = runpy.run_path(str(score))
    pattern = re.compile(re.escape("Final: ") + "(" + module["EXACT_NUMBER"] + ")")

    def parse(text, terminal):
        lane = {"terminal": terminal, "text_hex": text.encode().hex()}
        status, answer, _ = module["parse_line"](lane, pattern, "Final:", "any")
        return status, answer

    return parse, digest(score)


def freeze(paper, model, output):
    prior = paper / "04_IST转投工作稿/reviewer-evidence/parallel-scale"
    rows = read_json(prior / "schedule.json")
    eligible = read_json(prior / "roster.json")
    main = [eligible[j] for j in POSITIONS]
    batches = []
    for item in main:
        ten = [r for r in rows if r["id"] == item["id"]]
        assert len(ten) == 10
        assert len({row["prompt_hex"] for row in ten}) == 1
        original = ten[:WIDTH]
        all_seeds = [seed for row in original for seed in row["seeds"]]
        assert len(set(all_seeds)) == WIDTH**2
        assert len({int(seed, 16) % (1 << 63) for seed in all_seeds}) == WIDTH**2
        for anchor, row in enumerate(original):
            assert all(row["seeds"][j] == ten[WIDTH + (anchor+j) % WIDTH]["seeds"][j]
                       for j in range(WIDTH))
        batches.append({"id": item["id"], "gold": item["gold"], "rows": ten,
                        "repeat": original[0]["batch"]})
    frozen = {
        "schema": 1,
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "questions": batches,
        "schedule_sha256": digest(prior / "schedule.json"),
        "roster_sha256": digest(prior / "roster.json"),
        "scorer_sha256": numeric_scorer(paper)[1],
        "archive_plan_sha256": digest(prior.parent / "vllm-metal-endpoint/prereg.json"),
        "archive_capture_sha256": digest(prior.parent / "vllm-metal-endpoint/main.jsonl.gz"),
        "apc_verifier_sha256": digest(Path(__file__).with_name("verify_apc.py")),
        "code_sha256": digest(Path(__file__)),
        "model_files": {f.name: digest(f) for f in (model / "config.json",
                        model / "tokenizer.json", model / "model.safetensors")},
        "layout": {"width": WIDTH, "sampling_n": 1, "profile": "vllm-metal-0.34.0",
                   "async_scheduling": False, "enable_prefix_caching": True,
                   "arm_orders": ARM_ORDERS,
                   "controlled_exposure": "cold clears preexisting blocks before admission but retains within-step reuse; warm starts each measured group with primed blocks",
                   "gate": "all five enter one scheduler step; cold first misses and later four hit; warm all five hit; every hit returns the maximal in-prompt full-block prefix",
                   "primer": "one separately seeded request, exact prompt, generation cap one",
                   "registered_primary": "warm/cold same-tape strict-three released label or abstention",
                   "within_profile": "cyclic aligned comparison analyzed per exposure",
                   "time_to_compare": "not an endpoint under instrumentation",
                   "underlying_rows_auditor_sha256": digest(Path(__file__).with_name("summarize_audit.py")),
                   "max_num_batched_tokens": 2048, "max_model_len": 1024,
                   "temperature": 1.0, "top_p": 1.0, "top_k": 8, "max_tokens": CAP,
                   "request_seed": "historical tape label constrained to signed 63 bits",
                   "native_key": "vLLM-Metal BLAKE2b(seed, generated count) then Metal per-row Gumbel",
                   "termination": "abort between steps at first strict-complete Final line; Fallback EOS/cap",
                   "strict_three": "all five parseable and at least three matching labels; null otherwise",
                   "wrong_release": "released label differs from stored GSM8K gold",
                   "primary": "decision label changes at complete, verified blocks",
                   "cutoff_seconds": 480,
                   "amendment_trigger": "original-cohort cold-positive evidence before this cohort ran",
                   "sampling_branch_required": "one observed Metal random kernel for every sampled row"},
    }
    with output.open("x", encoding="utf-8") as out:
        json.dump(frozen, out, indent=2, ensure_ascii=False)
        out.write("\n")
    print("Frozen question order:", [r["id"] for r in batches], flush=True)


def install_trace(stream):
    import mlx.core as mx
    from vllm_metal.v1 import sampling_batch
    from vllm_metal.v1.model_runner import MetalModelRunner

    sampling = sampling_batch.SamplingBatch
    original_key = sampling_batch.native_sampling_key
    original_sample = sampling._native_random_tokens.__func__
    original_step = MetalModelRunner._sample_paged_batch
    current = None

    def block(objs):
        stream.write(json.dumps(objs, separators=(",", ":")) + "\n")

    def traced_key(seed, step, *, domain="seed"):
        key = original_key(seed, step, domain=domain)
        if current is not None:
            current["derive"].append((int(seed), int(step), domain))
        return key

    def traced_native(cls, logits, params, key, *, row_keys=None):
        out = original_sample(cls, logits, params, key, row_keys=row_keys)
        if current is not None:
            assert key is None and row_keys is not None and all(x is not None for x in row_keys)
            current["kernel"].append(([(int(p.seed), p.top_k) for p in params],
                                      mx.stack(row_keys).tolist(), out.tolist()))
        return out

    def traced_step(runner, grammar_output=None):
        nonlocal current
        state = runner._execute_model_state
        if state is None:
            return original_step(runner, grammar_output)
        # Packed decode segments are followed by packed/new prefill segments.
        packed = [req for req, _ in state.decode_reqs] + [p.req_id for p in state.prefill_reqs]
        scheduled = dict(state.scheduler_output.num_scheduled_tokens)
        assert set(packed) == set(scheduled), (packed, scheduled)
        inputs = [(req, int(s.sampling_params.seed), s.generated_tokens, "decode")
                  for req, s in state.decode_reqs]
        inputs += [(r.req_id, int(r.sampling_params.seed), 0, "prefill")
                   for r in state.prefill_reqs if r.prompt_len is not None]
        current = {"derive": [], "kernel": []}
        try:
            batch, scheduler_output = original_step(runner, grammar_output)
            calls = current
        finally:
            current = None

        # The native API samples plain decode rows first, then finished prefills.
        derives = calls["derive"]
        assert derives == [(seed, j, "seed") for _, seed, j, _ in inputs], (derives, inputs)
        raw = [(seed, top_k, key, tok)
               for params, keys, tokens in calls["kernel"]
               for (seed, top_k), key, tok in zip(params, keys, tokens, strict=True)]
        observed = dict(zip(batch.req_ids, batch.sampled_tokens, strict=True))
        sampled = []
        for (req, seed, pos, phase), (seen_seed, top_k, key, token) in zip(inputs, raw, strict=True):
            assert seen_seed == seed and top_k == 8
            assert observed[req] == [token], (observed[req], token)
            sampled.append({"request_id": req, "seed": seed, "position": pos, "phase": phase,
                            "key_u32": key, "token_id": token})
        block({"kind": "paged_step", "packed": packed, "num_scheduled_tokens": scheduled,
               "cu_seqlens": list(state.cu_seqlens), "samples": sampled,
               "new_request_prefix_counts": {r.req_id: r.num_computed_tokens
                   for r in state.scheduler_output.scheduled_new_reqs},
               "prefill": {p.req_id: [p.start_pos, len(p.token_ids), p.prompt_len]
                   for p in state.prefill_reqs}})
        return batch, scheduler_output

    sampling_batch.native_sampling_key = traced_key
    sampling._native_random_tokens = classmethod(traced_native)
    MetalModelRunner._sample_paged_batch = traced_step
    return block


def perform(engine, spec, params_type, trace, parse, question, kind, *, cap=CAP, exposure=None, reset_before=False):
    pro = bytes.fromhex(spec["prompt_hex"]).decode()
    seeds = [int(x, 16) % (1 << 63) for x in spec["seeds"]]
    calls = []
    for slot, seed in enumerate(seeds):
        external = f'{exposure}:{question["id"]}:{kind}:{spec["batch"]}:{slot}'
        params = params_type(n=1, temperature=1.0, top_p=1.0, top_k=8, seed=seed,
                             max_tokens=cap, stop_token_ids=[151645, 151643])
        internal = engine.add_request(external, pro, params)
        calls.append({"slot": slot, "seed": seed, "external_id": external, "internal_id": internal})
    by_external = {c["external_id"]: c for c in calls}
    trace({"kind": "begin", "question_id": question["id"], "arm": kind, "batch": spec["batch"],
           "requests": calls, "exposure": exposure, "reset_before": reset_before,
           "prompt_sha256": sha256(pro.encode()).hexdigest()})
    done = {}
    started = time.monotonic()
    while engine.has_unfinished_requests():
        stop = []
        for record in engine.step():
            req = record.request_id
            assert len(record.outputs) == 1 and req in by_external
            out = record.outputs[0]
            if req in done:
                continue
            body = out.text
            state, label = parse(body, "cap")
            if label is not None:
                terminal = "answer_line"
                if not record.finished:
                    stop.append(req)
            elif record.finished:
                terminal = {"stop": "eog", "length": "cap"}.get(out.finish_reason,
                                                                    out.finish_reason)
                state, label = parse(body, terminal)
            else:
                continue
            done[req] = {**by_external[req], "text": body, "endpoint": terminal, "parse_status": state,
                         "parsed": label, "token_ids": list(out.token_ids),
                         "finish_reason": out.finish_reason, "stop_reason": out.stop_reason,
                         "prompt_tokens": len(record.prompt_token_ids),
                         "num_cached_tokens": record.num_cached_tokens}
        if stop:
            engine.abort_request(stop)
    assert list(sorted(done)) == list(sorted(by_external)), (done, by_external)
    trace({"kind": "end", "question_id": question["id"], "arm": kind, "batch": spec["batch"],
           "seconds": time.monotonic() - started,
           "outputs": sorted(done.values(), key=lambda x: x["slot"])})
    print(question["id"], kind, spec["batch"], [d["parsed"] for d in done.values()], flush=True)


class RoutedStream:
    active = None

    def write(self, line):
        self.active.write(line)


def run(paper, model, plan, output):
    import importlib.metadata

    for pkg in ("vllm", "vllm-metal", "torch", "mlx", "mlx-metal"):
        print(pkg, importlib.metadata.version(pkg), flush=True)
    for key, value in {
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "VLLM_NO_USAGE_STATS": "1", "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_METAL_NATIVE_SAMPLING": "1", "VLLM_MLX_DEVICE": "gpu",
    }.items():
        assert os.getenv(key) == value, key
    frozen = read_json(plan)
    config = frozen["layout"]
    parse, parser_sha = numeric_scorer(paper)
    assert parser_sha == frozen["scorer_sha256"]
    assert all(digest(model / name) == checksum for name, checksum in frozen["model_files"].items())
    assert frozen["code_sha256"] == digest(Path(__file__))
    assert frozen["apc_verifier_sha256"] == digest(Path(__file__).with_name("verify_apc.py"))
    assert config["underlying_rows_auditor_sha256"] == digest(Path(__file__).with_name("summarize_audit.py"))
    from vllm import LLM, SamplingParams
    from vllm.platforms import current_platform
    import mlx.core as mx

    assert type(current_platform).__name__ == "MetalPlatform"
    output.mkdir(exist_ok=False)
    with ExitStack() as stack:
        streams = {arm: stack.enter_context((output / f"{arm}.jsonl").open(
            "x", encoding="utf-8", buffering=1)) for arm in ("cold", "warm", "primers")}
        chronology = stack.enter_context((output / "chronology.jsonl").open(
            "x", encoding="utf-8", buffering=1))
        sink = RoutedStream()
        trace = install_trace(sink)
        llm = LLM(
            model=str(model), tokenizer=str(model), enforce_eager=True,
            async_scheduling=False, enable_prefix_caching=True,
            max_num_seqs=WIDTH, max_num_batched_tokens=config["max_num_batched_tokens"],
            max_model_len=config["max_model_len"], gpu_memory_utilization=0.3,
        )
        assert mx.default_device() == mx.gpu, mx.default_device()
        engine = llm.llm_engine
        active = engine.vllm_config.cache_config
        assert active.enable_prefix_caching is True
        for arm, stream in streams.items():
            sink.active = stream
            trace({"kind": "meta", "profile": config, "plan_sha": digest(plan), "smoke": False,
                   "active_apc": True, "block_size": active.block_size, "exposure": arm})
        for qi, (question, order) in enumerate(zip(frozen["questions"], ARM_ORDERS, strict=True)):
            row = next(r for r in question["rows"] if r["batch"] == question["repeat"])
            for arm in order:
                if arm == "warm":
                    reset = engine.reset_prefix_cache()
                    assert reset is True
                    sink.active = streams["primers"]
                    primer = {"batch": -1, "seeds": [f"{2**62+qi:x}"], "prompt_hex": row["prompt_hex"]}
                    perform(engine, primer, SamplingParams, trace, parse, question, "prime", cap=1,
                            exposure=arm, reset_before=reset)
                    chronology.write(json.dumps([question["id"], arm, "prime", -1, reset])+"\n")
                sink.active = streams[arm]
                for kind, group in [("main", r) for r in question["rows"]] + [("repeat", row)]:
                    reset = engine.reset_prefix_cache() if arm == "cold" else False
                    assert reset is (arm == "cold")
                    perform(engine, group, SamplingParams, trace, parse, question, kind,
                            exposure=arm, reset_before=reset)
                    chronology.write(json.dumps([question["id"], arm, kind, group["batch"], reset])+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["freeze", "run"])
    parser.add_argument("paper", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.paper, args.model, args.plan)
    else:
        assert args.out is not None
        run(args.paper, args.model, args.plan, args.out)
