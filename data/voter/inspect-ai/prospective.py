"""Apply the frozen upstream reducer comparison to the complete new APC cohort."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from analyze_inspect import analyze, digest


def main():
    cli = ArgumentParser()
    cli.add_argument("pairs",type=Path,help="Verified APC prospective voter input")
    cli.add_argument("roster",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    roster=json.loads(args.roster.read_bytes())
    prior=json.loads(Path(__file__).with_name("freeze.json").read_bytes())
    input_provenance=json.loads(args.pairs.read_bytes())
    pairs=sorted(input_provenance["pairs"],key=lambda p:(p["question"],str(p["batch"])))
    gold={q["id"]:q["gold"] for q in roster["questions"]}
    assert input_provenance["condition"]=="APC"
    assert len(pairs)==500 and len(gold)==50
    assert Counter(p["question"] for p in pairs)==dict.fromkeys(gold,10)
    assert len({(p["question"],p["batch"]) for p in pairs})==500
    subset=prior | {
        "cohort": "50 frozen new questions, fixed-seed cache policy contrasts only",
        "inputs":{"verified_pairs":digest(args.pairs),"roster":digest(args.roster)},
        "pairs":[{"question":p["question"],"batch":p["batch"],"gold":gold[p["question"]],
                  "off":p["x"],"reset":p["z"]} for p in pairs],
    }
    with TemporaryDirectory() as tmp:
        frozen=Path(tmp)/"input.json"
        frozen.write_text(json.dumps(subset,indent=2)+"\n")
        result=analyze(frozen)
    result["input_hashes"]=subset["inputs"]
    payload = json.dumps(result, indent=2) + "\n"
    if args.check:
        assert args.out.read_text(encoding="utf-8") == payload
    else:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    for key,stat in result["results"].items():
        print(key,stat["pairs"],stat["with_differences_any_mix"],stat["with_differences_at_endpoint"],
              len(stat["only_mixed_input_detectable"]),sep="\t")


if __name__=="__main__":
    main()
