"""Verify rollout archive alignment, label hygiene and exact reproducibility."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import json
from math import isfinite
from pathlib import Path
from diagnose_dice_variance import dice
from fit_replicated_teacher import TAPES,draw,tape_seeds
from planning_graph_afterstate import DIM,KINDS,configure
from train_replicated_teacher import init

def verify(report):
    rows=report["counterfactual_raw"]
    scheduled={(s+i,i,p,strict) for s,n,strict in report["calibration_schedule"].values()
               for i in range(n) for p in range(4)}
    assert len(scheduled)==len(rows)
    assert {tuple(r[:4]) for r in rows}==scheduled
    fit=set();held=set()
    count=Counter();counts_per_tape=Counter()
    for seed,i,p,strict,data in rows:
        if data is None:
            count["no_eligible_menu"]+=1
            continue
        (held if i%4==0 else fit).add(seed)
        count["held" if i%4==0 else "fit"]+=1
        turn,a,b,gap,x,y,old,new,tapes=data
        assert 19<=turn<=135 and a!=b and a[0] in KINDS and b[0] in KINDS
        assert isfinite(gap) and gap>=-6
        assert len(x)==len(y)==DIM and all(map(isfinite,(*x,*y)))
        assert len(tapes)==len(old)==len(new)==len(TAPES)==6
        assert tapes==tape_seeds(seed,p,turn)
        assert len({tuple(islice(dice(q),24)) for q in tapes})==6
        counts_per_tape.update(tapes)
        for u,v in zip(old,new):
            for r in (u,v):
                assert len(r)==3 and r[0] in (0,1) and -12<=r[1]<=12 and isfinite(r[2])
            count["paired_rollouts"]+=1
            count["discordant_winners"]+=u[0]!=v[0]
    assert not fit & held
    assert max(counts_per_tape.values(),default=1)==1
    assert count["fit"]==report["fit_counts"]["fit"]
    assert count["held"]==report["fit_counts"]["board_held"]
    if report["candidate"] is not None:
        configure(report["candidate"]["graph_afterstate"])
        assert report["fit_diagnostics"]["arms"][report["selected"]]["eligible"]
    if report["decision"]=="promote":
        assert report["screen"]["paired"]["gain"]>=.015
        assert report["mirror"]["paired"]["ci95"][0]>-.03
        assert report["strong"]["paired"]["gain"]>=.02
        assert report["strong"]["paired"]["ci95"][0]>0
        assert not any(r["unfinished"] for p in ("screen","mirror","strong") for r in report[p]["summary"].values())
    return {**count,"fit_boards":len(fit),"held_boards":len(held),
            "reused_tapes":sum(n-1 for n in counts_per_tape.values())}


def lists(x):
    if isinstance(x,(tuple,list)):return [lists(a) for a in x]
    return x


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    r=json.loads(args.report.read_text())
    meta=verify(r)
    cat={v["id"]:v for v in json.loads((args.pages/"bots.json").read_text())}
    graph=(args.pages/cat["graph-imitation"]["path"]).read_bytes()
    selected={}
    for row in r["counterfactual_raw"]:
        if row[4]:
            # Stratify mixed and strict, both folds, and trade vs nontrade.
            selected.setdefault((row[3],row[1]%4==0,row[4][1][0]=="confirm"),row)
    sources=list(selected.values())
    with ProcessPoolExecutor(max_workers=7,initializer=init,
         initargs=(str(args.pages/"runtime"),r["incumbent_config"],graph)) as pool:
        for original,replayed in zip(sources,pool.map(draw,[tuple(t[:4]) for t in sources])):
            assert original==lists(replayed),"Counterfactual row did not replay"
    meta["exact_replayed_source_rows"]=len(sources)
    args.output.write_text(json.dumps(meta,indent=2)+"\n")
    print(meta,flush=True)


if __name__=="__main__":
    main()
