"""Rebuild the main tables from the six compressed capture files.

Use Python 3.12 and leave assertions enabled. The optional output directory
must be new. Otherwise all intermediate products are discarded after checks.
"""
import argparse
import gzip
from hashlib import file_digest
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent


def unpack(source, target):
    with gzip.open(source, "rb") as src, target.open("xb") as dst:
        shutil.copyfileobj(src, dst)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def rebuild(metal, out):
    freeze = metal / "freeze.json"
    records = metal / "records"
    archived = metal / "results"
    captures = out / "captures"
    captures.mkdir()
    for i in (0, 1):
        partial = out / f"off-{i}.partial.jsonl"
        suffix = out / f"off-{i}.suffix.jsonl"
        unpack(records / (partial.name + ".gz"), partial)
        unpack(records / (suffix.name + ".gz"), suffix)
        subprocess.run([sys.executable, "-B", HERE / "join_apc50.py",
                        "--freeze", freeze, "--partial", partial, "--resumed", suffix,
                        "--out", captures / f"off-{i}.jsonl"], check=True)
        unpack(records / f"reset-{i}.jsonl.gz", captures / f"reset-{i}.jsonl")
    hashes = {}
    for line in (archived / "verified-capture.sha256").read_text().splitlines():
        digest, name = line.split(None, 1)
        hashes[name] = digest
    for path in sorted(captures.glob("*.jsonl")):
        if sha(path) != hashes["results/captures/" + path.name]:
            raise ValueError(f"Capture differs from its recorded digest: {path.name}")
    dest = out / "primary"
    subprocess.run([sys.executable, "-B", HERE / "analyze_apc50.py", "--freeze", freeze,
                    "--captures", captures, "--output", dest], check=True)
    for name in ("summary.json", "pairs.jsonl"):
        if (dest / name).read_bytes() != (archived / name).read_bytes():
            raise ValueError(f"Reconstructed output differs: {name}")
        if sha(dest / name) != hashes["results/" + name]:
            raise ValueError(f"Recorded digest differs: {name}")
        print(f"{name} matches byte for byte ({sha(dest / name)})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metal", type=Path, default=HERE.parent / "data" / "metal")
    parser.add_argument("--output", type=Path, help="New directory for intermediate files and primary results")
    args = parser.parse_args()
    if not __debug__ or sys.flags.optimize:
        parser.error("Run with assertions enabled")
    if args.output is None:
        with TemporaryDirectory() as tmp:
            rebuild(args.metal, Path(tmp))
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        rebuild(args.metal, args.output)


if __name__ == "__main__":
    main()
