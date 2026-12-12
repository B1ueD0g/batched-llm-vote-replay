"""Portable adapter for the frozen Metal experiment. No model access in check mode."""
from argparse import ArgumentParser, Namespace
from contextlib import redirect_stdout
from hashlib import file_digest
from importlib import metadata
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import os
import platform
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MAIN = "61ce526eace3adbb88a59ec128952fc2f73d84511a68530a212f239c25f229da"
SALT = "76fc81d1c2882b473ef6cec5a6325c32e370e14c2de80078937902c8e054397c"
COMP = "17b6940dcfbf6941c7b71ef723ebc5f706d9e4718c29133d0c68185a7ed262af"


def require(path, expected):
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != expected:
            raise SystemExit(f"SHA-256 mismatch for {path.name}")


def run():
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["check", "preflight", "capture", "namespace", "companions"])
    cli.add_argument("--base", type=Path, required=True, help="Extracted release 1.0.0 root")
    cli.add_argument("--model", type=Path, help="Local checkpoint directory for Metal")
    cli.add_argument("--output", type=Path, help="New directory outside the replication package")
    args = cli.parse_args()
    base = args.base.resolve()
    scripts = base / "scripts"
    metal = base / "data/metal"
    results = metal / "results"
    plan = metal / "freeze.json"
    salt_plan = results / "followup/freeze.json"
    comp_plan = results / "companion-followup/freeze.json"
    for path, digest in [
        (plan, MAIN), (salt_plan, SALT), (comp_plan, COMP),
        (scripts / "analyze_apc50.py", "093ed93bff41477f8ab9bcc1f4ce27643dd7b46d7516f5b0ab44a87712f50e90"),
        (scripts / "verify_metal_independently.py", "52e0173c36c1e5158120d31f1253dc5cf846a63d60e62ecff9ff78e1683f4960"),
    ]:
        require(path, digest)

    import json
    frozen, salt, comp = (json.loads(p.read_bytes()) for p in (plan, salt_plan, comp_plan))
    hashes = frozen["nondata_hashes"]
    assert salt["main_freeze_sha256"] == comp["primary_freeze_sha256"] == MAIN
    assert salt["pairs_sha256"] == comp["primary_pairs_sha256"]
    assert comp["provider_hashes"] == hashes
    for path, digest in [
        (HERE / "run_apc50.py", hashes["run_source"]),
        (HERE / "model_audit.py", hashes["legacy_instrumentation"]),
        (scripts / "score_natural.py", hashes["source_scorer"]),
        (HERE / "followup_salt.py", salt["source_sha256"]),
        (HERE / "followup_companions.py", comp["runner_sha256"]),
        (results / "pairs.jsonl", salt["pairs_sha256"]),
        (results / "summary.json", comp["primary_summary_sha256"]),
    ]:
        require(path, digest)
    sys.path[:0] = [str(HERE), str(scripts)]
    import run_apc50 as runner
    import analyze_apc50 as analysis
    import followup_salt as namespace
    import followup_companions as companions

    analysis.verify_plan(frozen)
    assert frozen["versions"] == runner.PROFILE
    assert frozen["checkpoint_sha256"] == runner.MODEL_FILES
    schedule = [(profile, chunk["chunk"]) for chunk in frozen["profile_order"]
                for profile in chunk["profiles"]]
    assert schedule == [("off", 0), ("reset", 0), ("reset", 1), ("off", 1)]
    assert {c["profile"] for c in comp["cases"]} == {"reset"}
    with TemporaryDirectory(prefix="apc50-") as work:
        paper = Path(work)
        for source, relative in [(HERE / "model_audit.py", runner.LEGACY_PATH),
                                 (scripts / "score_natural.py", runner.SCORER_PATH)]:
            target = paper / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        runner.probe_module(paper).numeric_scorer(paper)
        print("Plan, sources, scorer and selection inputs verified. 50 questions, 4 ordered shards.")
        tests = {
            "namespace": (namespace.launch, namespace.verify, salt_plan, "fresh"),
            "companions": (companions.capture, companions.verify, comp_plan, "reset"),
        }
        if args.action == "check":
            for label, (_, verify, freeze, name) in tests.items():
                trace, report = paper / f"{name}.jsonl", paper / f"{name}-verified.json"
                with gzip.open(freeze.parent / f"{trace.name}.gz", "rb") as f, trace.open("xb") as dest:
                    shutil.copyfileobj(f, dest)
                with redirect_stdout(StringIO()):
                    verify(Namespace(freeze=freeze, paper=paper, capture=trace, output=report, profile="reset"))
                assert report.read_bytes() == (freeze.parent / report.name).read_bytes()
                print(f"{label} verification matches the archived report byte for byte.")
            return
        if not args.model or not args.model.is_dir():
            cli.error("--model must point to the local MLX checkpoint")
        if sys.version_info[:2] != (3, 12) or (sys.platform, platform.machine()) != ("darwin", "arm64"):
            cli.error("Native runs require Apple Silicon macOS and Python 3.12")
        model = args.model.resolve()
        for filename, digest in runner.MODEL_FILES.items():
            require(model / filename, digest)
        for line in (metal / "runtime.txt").read_text().splitlines():
            if "==" in line:
                package, version = line.split("==")
                if metadata.version(package) != version:
                    cli.error(f"Expected {line}")
        print("Checkpoint and recorded package versions verified.")
        if args.action == "preflight":
            return
        if not args.output:
            cli.error("Supply a new --output directory.")
        out = args.output.resolve()
        if any(out.is_relative_to(p) for p in (base, HERE.parent, model)):
            cli.error("Choose an output location outside the release, supplement and model.")
        out.mkdir(parents=True, exist_ok=False)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
                          DO_NOT_TRACK="1", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                          VLLM_METAL_NATIVE_SAMPLING="1", VLLM_MLX_DEVICE="gpu",
                          TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1")
        if args.action in tests:
            launch, verify, freeze, name = tests[args.action]
            trace = out / f"{name}.jsonl"
            launch(Namespace(freeze=freeze, paper=paper, model=model, output=trace, profile="reset"))
            verify(Namespace(freeze=freeze, paper=paper, capture=trace,
                             output=out / f"{name}-verified.json", profile="reset"))
            return

        captures = out / "captures"
        for profile, i in schedule:
            subprocess.run([sys.executable, "-I", "-B", HERE / "run_apc50.py", "--paper", paper,
                            "--model", model, "capture", "--freeze", plan, "--out",
                            captures / f"{profile}-{i}.jsonl", "--profile", profile, "--chunk", str(i)],
                           check=True)
        analysis.main(Namespace(freeze=plan, captures=captures, output=out / "primary"))
        reader = [sys.executable, "-I", "-B", scripts / "verify_metal_independently.py",
                  "--plan", plan, "--scorer", scripts / "score_natural.py",
                  "--out", out / "metal-independent.json"]
        for profile in ("off", "reset"):
            for i in (0, 1):
                reader.extend([f"--{profile}", captures / f"{profile}-{i}.jsonl"])
        subprocess.run(reader, check=True)
        report = runner.read(out / "primary/summary.json")
        if report["issues"] or report["verified_groups"] != {"off": 1000, "reset": 1000}:
            raise SystemExit("Incomplete run. Review the primary report before using results.")


if __name__ == "__main__":
    run()
