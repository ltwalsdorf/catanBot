"""Frozen closure score nominates a premium; terminal replay separates price from refusal."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from subprocess import check_output

import numpy as np
from collect_move_rank_replicated import init as setup
from collect_move_rank_trade_coverage import branch, options, public_row
from collect_premium_closure import describe, projects
from fit_dense_value import CONTROL, PIN
from fit_premium_closure import predict
from run import Simulation
from simulator import Action
import train_discard_horizon as core
from train_planning_v2 import save
import validate_strong as standard

SEED=30847000
TAPES=8
FIT_PIN="0be5de926c4362ad6dda0571fb02d9fde7128d2baa0b31ae73c345f12494a4fb"
REJECT=Action("reject")
_MODEL=None
_CUT=None


def init(root,champ,graph,model,threshold):
    global _MODEL,_CUT
    setup(root,champ,graph)
    _MODEL,_CUT=model,threshold


def collect(job):
    seed,i,seat,strict=job
    order=i%6
    start=(8,16,24,32)[(i//6+seat)%4]
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,seat,standard.ORDERS[order],strict),
                   resource_observers=True)
    counts=dict(eligible=0,above=0)
    picked=None
    for _ in range(20000):
        if sim.game.winner is not None:
            return dict(seed=seed,seat=seat,strict=strict,order=order,minimum=start,counts=counts,menu=picked)
        b,v=sim.decision()
        locked=bool(b.cert_queue) if v.seat==seat else False
        a=b.choose(v)
        o=v.offer
        if (picked is None and v.seat==seat and not locked and v.turn>=start and v.phase=="main"
            and o is not None and o.target==seat and REJECT in v.actions and max(v.scores)<9
            and not b.last_certificate and not b.last_winning_quote):
            new=next((m for m in options(b,v,a,"incoming") if sum(m.args[2])==2),None)
            if new is not None:
                counts["eligible"]+=1
                x=describe(b,v,new,projects(v,o.maker),projects(v,v.seat))
                p=float(predict(np.array([x]),_MODEL)[0])
                if p>=_CUT:
                    counts["above"]+=1
                    base=((seed*4+seat)*1024+v.turn)*16
                    moves={"incumbent":a,"premium":new}
                    if a!=REJECT:
                        moves["reject"]=REJECT
                    picked=dict(probability=p,features=x,anchor_reject=a==REJECT,
                        arms={k:dict(public_row(v,m),labels=[branch(sim,m,base+t,seat) for t in range(TAPES)])
                              for k,m in moves.items()})
        sim.advance(a)
    raise RuntimeError("Incomplete source")


def summary(rows,by):
    cases=[(r["seed"],r["menu"]["arms"]) for r in rows if r["menu"] and by in r["menu"]["arms"]]
    if not cases:
        return dict(cases=0,boards=0)
    pairs=[(a,b) for _,m in cases for a,b in zip(m[by]["labels"],m["premium"]["labels"])]
    return dict(cases=len(cases),boards=len(set(s for s,_ in cases)),pairs=len(pairs),
        comparator_wins=sum(a[0] for a,b in pairs),premium_wins=sum(b[0] for a,b in pairs),
        comparator_confirmed_positions=sum(any(a[2] for a in m[by]["labels"]) for _,m in cases),
        premium_exact_positions=sum(any(a[3] for a in m["premium"]["labels"]) for _,m in cases),
        paired_win_delta=mean(b[0]-a[0] for a,b in pairs),
        paired_net_cards=sum(b[4]-a[4] for a,b in pairs),
        paired_near_builds=sum(b[5]-a[5] for a,b in pairs),
        tape_halves=[mean(b[0]-a[0] for _,m in cases for a,b in
                     zip(m[by]["labels"][4*h:4*h+4],m["premium"]["labels"][4*h:4*h+4]))
                     for h in (0,1)])


def main():
    ap=ArgumentParser(description=__doc__)
    for name in ("fit","data","output"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    ap.add_argument("--seed",type=int,default=SEED)
    a=ap.parse_args()
    fit=a.fit.read_bytes()
    if sha256(fit).hexdigest()!=FIT_PIN:
        raise ValueError("Unexpected frozen closure head")
    fr=json.loads(fit)
    data=a.data.read_bytes()
    if sha256(data).hexdigest()!=fr["dataset_sha256"]:
        raise ValueError("Unexpected calibration source")
    model=fr["model"]["closure"]
    seen=json.loads(gzip.decompress(data))
    f=[q["x"] for g in seen if not g["hold"] and not g["strict"] for c in g["contexts"]
       for q in c if not q["natural"] and q["x"][0]==2]
    cutoff=float(np.quantile(predict(np.asarray(f),model),.80,method="higher"))
    d=Path("docs")
    i={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    champ=(d/i[CONTROL]["path"]).read_bytes()
    graph=(d/i["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:
        raise ValueError("Incumbent mismatch")
    jobs=[(a.seed+int(strict)*1000+i,i,s,strict)
          for strict in (False,True) for i in range(24) for s in range(4)]
    rows=[]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(d/"runtime"),json.loads(champ),graph,model,cutoff)) as pool:
        for r in pool.map(collect,jobs,chunksize=1):
            rows.append(r)
            if len(rows)%24==0:
                print(len(rows),"/",len(jobs),flush=True)
    z=a.output.with_suffix(".labels.json.gz")
    with z.open("wb") as raw,gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as out:
        out.write(json.dumps(rows,sort_keys=True,separators=(",",":")).encode())
    audit={}
    for strict in (False,True):
        g=[r for r in rows if r["strict"]==strict]
        split=dict(all_incumbent=summary(g,"incumbent"),
            different_controls=summary(g,"reject"),
            incumbent_already_reject=summary([r for r in g if r["menu"] and r["menu"]["anchor_reject"]],"incumbent"),
            incumbent_not_reject=summary([r for r in g if r["menu"] and not r["menu"]["anchor_reject"]],"incumbent"))
        split["contexts_examined"]=sum(r["counts"]["eligible"] for r in g)
        audit["strict" if strict else "ordinary"]=split
    got=audit["ordinary"]
    control=got["different_controls"]
    primary=got["all_incumbent"]
    floor=audit["strict"]["all_incumbent"]
    qualified=(primary["cases"]>=24 and control["cases"]>=16 and primary["premium_exact_positions"]>=8
        and min(primary["tape_halves"])>0 and min(control["tape_halves"])>0
        and floor["cases"]>=16 and min(floor["tape_halves"])>=-.02)
    report=dict(cutoff=cutoff,source_games=len(rows),rollouts=sum(len(g["menu"]["arms"])*TAPES for g in rows if g["menu"]),
        fit_sha256=FIT_PIN,dataset_sha256=sha256(z.read_bytes()).hexdigest(),tapes=TAPES,seed=a.seed,
        champion_sha256=PIN,simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        head=check_output(["git","rev-parse","HEAD"],text=True).strip(),audit=audit,
        decision="eligible for distinct full-game screen only" if qualified else "insufficient independent terminal evidence")
    save(a.output,report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
