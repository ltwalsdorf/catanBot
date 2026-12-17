"""Report paired diagnostic outcomes with exact per-alternative denominators."""
from argparse import ArgumentParser
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from train_planning_v2 import save


def audit(rows):
    cells=defaultdict(list)
    joint=defaultdict(set)
    for r in rows:
        regime="strict" if r["strict"] else "ordinary"
        joint[(regime,r["seat"],r["order"])].add(r["minimum"])
        for kind,opts in r["menus"].items():
            anchor=opts[0]
            for alt in opts[1:]:
                price=sum(alt["action"][1][2]) if kind=="incoming" else 0
                key=f'{regime}/{kind}/{price}'
                assert len(anchor["labels"])==len(alt["labels"])==8
                cells[key].append((r["seed"],anchor["labels"],alt["labels"]))
    result={}
    for key,choices in sorted(cells.items()):
        pairs=[(a,b) for _,first,second in choices for a,b in zip(first,second)]
        result[key]=dict(positions=len(choices),distinct_boards=len({seed for seed,_,_ in choices}),
            pairs=len(pairs),anchor_wins=sum(a[0] for a,b in pairs),alternative_wins=sum(b[0] for a,b in pairs),
            anchor_accept_events=sum(a[1] for a,b in pairs),alternative_accept_events=sum(b[1] for a,b in pairs),
            anchor_confirmed=sum(a[2] for a,b in pairs),alternative_confirmed=sum(b[2] for a,b in pairs),
            alternative_exact=sum(b[3] for a,b in pairs),net_card_delta=sum(b[4]-a[4] for a,b in pairs),
            near_build_delta=sum(b[5]-a[5] for a,b in pairs),
            terminal_delta_halves=[mean(b[0]-a[0] for _,first,second in choices
                for a,b in zip(first[4*h:4*(h+1)],second[4*h:4*(h+1)])) for h in (0,1)])
    return dict(diagnostics=result,scheduled_stage_coverage={"/".join(map(str,k)):sorted(v) for k,v in sorted(joint.items())})


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    summary=json.loads(a.dataset.read_bytes())
    raw=a.dataset.with_suffix(".labels.json.gz").read_bytes()
    if sha256(raw).hexdigest()!=summary["dataset_sha256"]:
        raise ValueError("Unverified trade data")
    rows=json.loads(gzip.decompress(raw))
    result=audit(rows)
    if not result["scheduled_stage_coverage"] or min(map(len,result["scheduled_stage_coverage"].values()))!=4:
        raise ValueError("Missing scheduled minimum-turn cells")
    save(a.output,result)
    print(json.dumps(result["diagnostics"],indent=2))


if __name__=="__main__":
    main()
