"""Offline replay and verification. Run with Python 3.12, assertions enabled."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
METAL = DATA / "metal"
VOTER = DATA / "voter"
SCRIPTS = ROOT / "scripts"
SUPPLEMENT = ROOT / "supplement"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def check_manifest():
    lines = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT) or digest(path) != expected:
            raise ValueError(f"Checksum mismatch for {name}")
    if not lines:
        raise ValueError("Empty manifest")
    print(f"Verified {len(lines)} SHA-256 digests.", flush=True)


def run(script, *args, cwd=ROOT):
    subprocess.run([sys.executable, "-B", script, *args], cwd=cwd, check=True)


def reconstruct():
    with TemporaryDirectory() as scratch:
        out = Path(scratch) / "replay"
        run(SCRIPTS / "rebuild_primary.py", "--output", out)
        files = out / "captures"
        run(SCRIPTS / "verify_metal_independently.py", "--plan", METAL / "freeze.json",
            "--scorer", SCRIPTS / "score_natural.py", "--off", files / "off-0.jsonl",
            "--off", files / "off-1.jsonl", "--reset", files / "reset-0.jsonl",
            "--reset", files / "reset-1.jsonl", "--out", out / "metal-independent.json")
        run(SCRIPTS / "paired_uncertainty.py", "--freeze", METAL / "freeze.json",
            "--pairs", out / "primary/pairs.jsonl", "--output", out / "paired_uncertainty.json")
        for name in ("metal-independent.json", "paired_uncertainty.json"):
            if (out / name).read_bytes() != (METAL / "results" / name).read_bytes():
                raise ValueError(f"Reconstruction mismatch for {name}")
            print(f"{name} matches byte for byte.", flush=True)


def voter_tests():
    # Recompute selection from inputs before running the archived assessment.
    sys.path.insert(0, str(SCRIPTS / "voter"))
    from voter_eval import case_plan
    records = [json.loads(row) for row in (METAL / "results/pairs.jsonl").read_bytes().splitlines()]
    for name, cohort, count in [("apc", "jss_apc_off_reset", 500), ("off", "jss_cyc_off", 250),
                                ("reset", "jss_cyc_reset", 250)]:
        src = VOTER / "prospective" / name
        rows = json.loads((src / "pairs.json").read_bytes())["pairs"]
        def index(items):
            return {(r["question"], r["batch"]): (r["x"], r["z"]) for r in items}
        labels = index([r for r in records if r["cohort"] == cohort])
        assert len(labels) == len(rows) == count and labels == index(rows)
        assert [case_plan(row) for row in rows] == json.loads((src / "selection.json").read_bytes())
        with TemporaryDirectory() as scratch:
            dest = Path(scratch)
            for f in (*src.glob("*.json"), *(SCRIPTS / "voter").glob("*.py")):
                shutil.copyfile(f, dest / f.name)
            run("voter_eval.py", "verify", cwd=dest)
        print(f"Recomputed {name} selection and voter results for {count} pairs.", flush=True)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--integrity-only", action="store_true", help="Check file digests only")
    args.add_argument("--rebuild", action="store_true", help="Reconstruct the main results from raw shards")
    args.add_argument("--voters", action="store_true", help="Verify the 17 synthetic voter variants")
    args.add_argument("--inspect", action="store_true", help="Run the historical Inspect AI comparison")
    args.add_argument("--extension", action="store_true", help="Verify the additional traces, proofs and historical comparisons")
    args.add_argument("--figures", type=Path, help="Write the six manuscript figures to a new directory")
    opts = args.parse_args()
    if not __debug__:
        args.error("Assertions must be enabled. Remove -O and PYTHONOPTIMIZE.")
    if opts.integrity_only and (opts.rebuild or opts.voters or opts.inspect or opts.extension or opts.figures):
        args.error("Use --integrity-only by itself.")
    check_manifest()
    if opts.integrity_only:
        return
    for script in ("check_pairs", "check_steps", "check_algorithms", "check_sensitivity"):
        run(SCRIPTS / (script + ".py"), DATA)
    if opts.rebuild:
        reconstruct()
    if opts.voters:
        voter_tests()
    if opts.inspect:
        folder = VOTER / "inspect-ai"
        run(folder / "prospective.py", VOTER / "prospective/apc/pairs.json",
            METAL / "freeze.json", folder / "prospective-results.json", "--check")
    if opts.extension:
        run(SUPPLEMENT / "verify_extension.py", ROOT)
    if opts.figures:
        target = opts.figures.resolve()
        target.mkdir(parents=True, exist_ok=False)
        run(SUPPLEMENT / "figures/make_figures.py", "--base", ROOT, "--output", target)
        assert {p.stem for p in target.glob("*.pdf")} == {
            "motivation", "overview", "method", "equal_budget", "reversal", "offline_coverage"
        }
    print("All requested checks passed.")


if __name__ == "__main__":
    main()
