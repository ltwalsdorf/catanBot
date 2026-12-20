"""Reproduce the pilot and run the fixed award-route challenger on 1,008 fresh games."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import planning_award_route as actor
import train_discard_horizon as runner
from train_planning_v2 import save

PILOT=(44647000,24)
FRESH=(44654000,252)
EXPECTED={"candidate":41,"incumbent":40}
CHAMP="planning-robust-evolution-70"
PIN="be57a94d82ebab00aa8c2f4fb9cb51b610ec8737d13ad8601e1ebede90aee13d"


def init(root,base,graph):
    runner.policy=actor.policy
    runner.init(root,base,graph)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    args=p.parse_args()
    out=args.output
    d=Path("docs")
    cat={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    champ,graph=[(d/cat[k]["path"]).read_bytes() for k in (CHAMP,"graph-imitation")]
    if sha256(champ).hexdigest()!=PIN:
        raise RuntimeError("Champion changed")
    base=json.loads(champ)
    configs=[("candidate",{**base,"award_route":"nearest"}),("incumbent",base)]
    meta=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
              lineups=[CHAMP,"graph-imitation","planning"],ruleset="classic-knight-preroll-v1",
              candidate=configs[0][1],pilot_start=PILOT[0],validation_start=FRESH[0],
              sha={k:sha256(v).hexdigest() for k,v in dict(champion=champ,graph=graph,
                  simulator=Path("simulator.py").read_bytes(),actor=Path(actor.__file__).read_bytes(),
                  evaluator=Path(__file__).read_bytes()).items()})
    report=json.loads(out.read_bytes()) if out.exists() else dict(meta)
    if any(report.get(k)!=v for k,v in meta.items()):
        raise RuntimeError("Evaluation provenance changed")
    with ProcessPoolExecutor(args.workers,initializer=init,initargs=(str(d/"runtime"),base,graph)) as pool:
        for name,(seed,boards) in (("pilot",PILOT),("validation",FRESH)):
            if name not in report:
                rows=runner.run(pool,configs,seed,boards,"strong",name+"_partial",out,report)
                report[name]=runner.describe(rows,seed,boards)
                save(out,report)
            panel=report[name]
            totals={k:r["wins"] for k,r in panel["summary"].items()}
            if any(r["unfinished"] for r in panel["summary"].values()):
                raise RuntimeError("Incomplete matches")
            if name=="pilot" and totals!=EXPECTED:
                raise RuntimeError("Did not reproduce original challenger")
            print(name,totals,panel["paired"],flush=True)
    report["status"]="complete"
    save(out,report)


if __name__=="__main__":
    main()
