"""Freeze and record the local, paired GSM8K/Metal APR experiment."""
from argparse import ArgumentParser
from datetime import datetime
from hashlib import file_digest, sha256
from importlib import metadata, util
import json
from pathlib import Path
from platform import machine, mac_ver
from decimal import Decimal
import os

WIDTH = 5
PROFILE = {"vllm": "0.34.0+cpu", "vllm-metal": "0.34.0",
           "torch": "2.16.0.dev20261013", "mlx": "0.32.4"}
SEED_DOMAIN = "fivefromone-jss-v1-2026-12-11"
MODEL_FILES = {
    "config.json": "ceb97c46fe17f523ac42c0f0254fd18d9589f8725f0bbbe0bef541f8ef84547a",
    "tokenizer.json": "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf",
    "model.safetensors": "f212cf6fb9923281a09c135e05d43a052ee5ef7121f5b1dc0b0fb2de80f97cfd",
}
LEGACY_PATH = "04_IST转投工作稿/reviewer-evidence/vllm-metal-apc/confirmation/model_audit.py"
DATA_PATH = "02_复现/原始实验记录/实验04_审稿补证/P4_自然数值先导/gsm8k-test.jsonl"
SCORER_PATH = "02_复现/原始实验记录/实验05_GSM8K正式验证/score_natural.py"
ARM_NAMES = ("anchor", "cyclic", "exact", "single")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def unique_write(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def probe_module(paper):
    path = paper / LEGACY_PATH
    spec = util.spec_from_file_location("fixed_legacy_apc_probe", path)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def namespaced_bits(*labels):
    return sha256(json.dumps([SEED_DOMAIN, *labels], separators=(",", ":")).encode()).digest()


def seed_hex(*labels):
    return f"{int.from_bytes(namespaced_bits(*labels)[:8], 'big') % (1 << 63):016x}"


def freeze(args):
    assert not args.output.exists()
    assert machine() == "arm64"
    assert {k: metadata.version(k) for k in PROFILE} == PROFILE
    assert {k: sha(args.model / k) for k in MODEL_FILES} == MODEL_FILES
    data = args.paper / DATA_PATH
    assert sha(data) == "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
    exclusion = read(args.exclusion)
    excluded = set(exclusion["excluded_rows"])
    record_path = (args.paper / LEGACY_PATH).with_name("freeze.json")
    historical = read(record_path)
    template = bytes.fromhex(historical["questions"][0]["rows"][0]["prompt_hex"]).decode()
    begin, _, end = template.partition("<|im_start|>user\n")
    _, _, end = end.partition("<|im_end|>\n<|im_start|>assistant\n")
    assert not end and begin.endswith("<|im_end|>\n")
    tokenizers = __import__("tokenizers")
    tokenizer = tokenizers.Tokenizer.from_file(str(args.model / "tokenizer.json"))
    rows = []
    for i, line in enumerate(data.read_text(encoding="utf8").splitlines(), 1):
        if i in excluded:
            continue
        item = json.loads(line)
        # Selection uses only fixed execution feasibility and public input metadata.
        prompt = begin + "<|im_start|>user\n" + item["question"] + "<|im_end|>\n<|im_start|>assistant\n"
        tokens = len(tokenizer.encode(prompt, add_special_tokens=False).ids)
        if tokens * WIDTH > 2048 or tokens + 192 > 1024:
            continue
        final = Decimal(item["answer"].rsplit("#### ", 1)[1].strip().replace(",", ""))
        gold = "0" if not final else format(final.normalize(), "f")
        rows.append((i, prompt, gold, tokens))
    rows.sort(key=lambda x: namespaced_bits("rank", x[0]))
    assert len(rows) >= 50
    result = []
    for number, (i, prompt, gold, tokens) in enumerate(rows[:50]):
        name = f"GSM8K-test-{i:04d}"
        anchor = [[seed_hex(name, "original", r, j) for j in range(WIDTH)] for r in range(WIDTH)]
        cyclic = [[anchor[(r-j) % WIDTH][j] for j in range(WIDTH)] for r in range(WIDTH)]
        matched = number % WIDTH
        single = [[anchor[matched][j] if j == r else seed_hex(name, "baseline-fresh", r, j)
                   for j in range(WIDTH)] for r in range(WIDTH)]
        assert len({x for row in anchor + single for x in row}) == 45
        arms = dict(anchor=anchor, cyclic=cyclic, exact=anchor, single=single)
        seed_groups = {arm: [{"batch": r, "seeds": row, "prompt_hex": prompt.encode().hex()}
                            for r, row in enumerate(tuples)]
                       for arm, tuples in arms.items()}
        remaining = [(arm, r) for arm in ARM_NAMES if arm != "anchor" for r in range(WIDTH)]
        remaining.sort(key=lambda a: namespaced_bits(name, "arm-order", *a))
        planned = [("anchor", r) for r in range(WIDTH)] + remaining
        result.append(dict(id=name, number=i, gold=gold, prompt_token_estimate=tokens,
                           matched_anchor=matched, groups=seed_groups, order=planned))
    plan = {
        "schema": "jss-cache-apc50-v1",
        "frozen_at": datetime.now().astimezone().isoformat(),
        "scope": "model execution on this Apple Metal setup; public benign GSM8K",
        "questions": result,
        "configuration": dict(temperature=1.0, top_p=1.0, top_k=8, max_tokens=192,
                              max_model_len=1024, max_num_batched_tokens=2048, width=WIDTH),
        "versions": PROFILE,
        "os_version": mac_ver()[0],
        "nondata_hashes": {
            "source_scorer": sha(args.paper / SCORER_PATH),
            "legacy_instrumentation": sha(args.paper / LEGACY_PATH),
            "run_source": sha(Path(__file__)),
        },
        "dataset_sha256": sha(data),
        "historical_exclusion_sha256": sha(args.exclusion),
        "checkpoint_sha256": MODEL_FILES,
        "sampling": "select 50 SHA-ranked admissible inputs from historical exclusions; no outcomes inspected",
        "eligible_questions": len(rows),
        "profile_order": [
            {"chunk": 0, "profiles": ["off", "reset"], "range": [0, 25]},
            {"chunk": 1, "profiles": ["reset", "off"], "range": [25, 50]},
        ],
        "primary": "strict-three decision label or abstention; direct APC compares same ordered anchor and cyclic seed tuples",
        "secondary": "within each profile compare cyclic/exact five anchors; per-slot equal five-call baseline assembles one preassigned matched anchor per question and arm; four remaining anchors are unobserved by baseline",
        "recheck_rule": "once primary analysis frozen, pick first by numeric stable wrong release (baseline strict state different) then other stable release change; include first stable unchanged question as control; independently rerun two groups twice per shared or unique salt state while APC remains enabled; retain unsuccessful cases",
        "scope_bound": "single node 3B MLX 4-bit; no new model/runtime; check full trace, coverage, same tape stability, real cache exposure",
    }
    unique_write(args.output, plan)
    print(f"Frozen {len(result)} questions, {len(rows)} eligible, plan SHA-256 {sha(args.output)}", flush=True)


def capture(args):
    frozen = read(args.freeze)
    assert not args.out.exists() and sha(Path(__file__)) == frozen["nondata_hashes"]["run_source"]
    assert sha(args.paper / LEGACY_PATH) == frozen["nondata_hashes"]["legacy_instrumentation"]
    assert sha(args.paper / SCORER_PATH) == frozen["nondata_hashes"]["source_scorer"]
    assert {k: sha(args.model / k) for k in MODEL_FILES} == MODEL_FILES
    assert {k: metadata.version(k) for k in PROFILE} == PROFILE
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "VLLM_NO_USAGE_STATS", "VLLM_METAL_NATIVE_SAMPLING"):
        assert os.getenv(key) == "1", key
    assert os.getenv("VLLM_ENABLE_V1_MULTIPROCESSING") == "0"
    assert machine() == "arm64"
    legacy = probe_module(args.paper)
    from vllm import LLM, SamplingParams
    from vllm.platforms import current_platform
    import mlx.core as mx

    assert type(current_platform).__name__ == "MetalPlatform"
    active_apc = args.profile == "reset"
    chunk = frozen["profile_order"][args.chunk]
    pending = frozen["questions"][slice(*chunk["range"])]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8", buffering=1) as stream:
        trace = legacy.install_trace(stream)
        llm = LLM(model=str(args.model), tokenizer=str(args.model), enforce_eager=True,
                  async_scheduling=False, enable_prefix_caching=active_apc, max_num_seqs=WIDTH,
                  max_num_batched_tokens=2048, max_model_len=1024, gpu_memory_utilization=0.3)
        assert mx.default_device() == mx.gpu
        engine = llm.llm_engine
        cfg = engine.vllm_config.cache_config
        assert cfg.enable_prefix_caching is active_apc
        trace({"kind": "meta", "plan_sha": sha(args.freeze), "smoke": False, "profile": args.profile,
               "active_apc": active_apc, "block_size": cfg.block_size, "exposure": args.profile,
               "chunk": args.chunk, "platform": type(current_platform).__name__})
        parse, _ = legacy.numeric_scorer(args.paper)
        for number, q in enumerate(pending, chunk["range"][0] + 1):
            for arm, r in q["order"]:
                if active_apc:
                    assert engine.reset_prefix_cache() is True
                legacy.perform(engine, q["groups"][arm][r], SamplingParams, trace, parse, q, arm,
                               exposure=args.profile, reset_before=active_apc)
            print(f"COMPLETE {args.profile} block {number}/50 {q['id']}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--paper", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--exclusion", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("capture")
    p.add_argument("--freeze", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", choices=("off", "reset"), required=True)
    p.add_argument("--chunk", type=int, choices=(0, 1), required=True)
    opts = parser.parse_args()
    (freeze if opts.command == "freeze" else capture)(opts)
