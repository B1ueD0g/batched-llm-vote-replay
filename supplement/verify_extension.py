"""Offline verification. Python 3.12, standard library. Does not start a model."""
import argparse, hashlib, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("release",type=Path,help="Extracted primary release 1.0.0")
    a=ap.parse_args()
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE.")
    def digest(p):
        with p.open('rb') as f:
            return hashlib.file_digest(f,'sha256').hexdigest()
    root=a.release.resolve()
    for line in (HERE/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1)
        p=(HERE/n).resolve()
        if not p.is_relative_to(HERE) or digest(p)!=h: raise SystemExit(f"Supplement digest mismatch: {n}")
    print("Supplement file digests verified.",flush=True)
    pairs=root/'data/metal/results/pairs.jsonl'
    if digest(pairs)!='fead377599181c41453bc3a43cea430417eb677031e68d8b08ac21e67061eedc':
        raise SystemExit('Unexpected base pairs file.')
    for test in (['coverage.py'], ['acquisition/replay.py','check','--base',root],
                 ['heldout/verify.py',root],['certificates/check.py','--pairs',pairs],
                 ['certificates/reversals.py','--pairs',pairs],['extra-voters/check.py','--pairs',pairs]):
        print(f"Verifying {test[0]}",flush=True)
        subprocess.run([sys.executable,'-I','-B',*test],check=True,cwd=HERE)
    print('All extension checks passed.')
if __name__=='__main__':
    main()
