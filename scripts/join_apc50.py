"""Join intact whole-question records from two parts of one registered shard."""
from argparse import ArgumentParser
import json
from pathlib import Path


def main():
    cli=ArgumentParser(description=__doc__)
    for name in ("freeze","partial","resumed","out"):
        cli.add_argument("--"+name,type=Path,required=True)
    args=cli.parse_args()
    plan=json.loads(args.freeze.read_bytes())
    with args.partial.open("rb") as first,args.resumed.open("rb") as second:
        header,alternate=first.readline(),second.readline()
        a,b=json.loads(header),json.loads(alternate)
        for key in ("kind","plan_sha","exposure","active_apc","block_size","profile","chunk","platform"):
            assert a[key]==b[key], key
        questions=plan["questions"][slice(*plan["profile_order"][a["chunk"]]["range"])]
        groups_per_question=len(questions[0]["order"])
        order=[(q["id"],role,rank) for q in questions for role,rank in q["order"]]
        verified_offset=first.tell()
        count=0
        while line:=first.readline():
            if not line.endswith(b"\n"):
                break
            entry=json.loads(line)
            if entry["kind"]=="end":
                assert order[count]==tuple(entry[k] for k in ("question_id","arm","batch"))
                count+=1
                if count%groups_per_question==0:
                    verified_offset=first.tell()
        joined_count=count//groups_per_question*groups_per_question
        with args.out.open("xb") as stream:
            stream.write(header)
            first.seek(len(header))
            remaining=verified_offset-first.tell()
            while remaining:
                block=first.read(min(remaining,1<<20))
                assert block
                stream.write(block)
                remaining-=len(block)
            for line in second:
                assert line.endswith(b"\n")
                entry=json.loads(line)
                if entry["kind"]=="end":
                    assert order[joined_count]==tuple(entry[k] for k in ("question_id","arm","batch"))
                    joined_count+=1
                stream.write(line)
            assert joined_count==len(order)
        print(f"Joined {count//groups_per_question} original question blocks with intact registered suffix")


if __name__=="__main__":
    main()
