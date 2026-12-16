"""Collect post-action states, fit true outcome, and compare held calibration."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import numpy as np
from planning_dense_value import FEATURES,COMMON,KINDS,policy,state_vector
from planning_certified_finish import advance,initial
from run import Simulation
from train_planning_v2 import save
import train_discard_horizon as runner
import validate_strong as standard

CONTROL="planning-robust-evolution-70"
PIN="be57a94d82ebab00aa8c2f4fb9cb51b610ec8737d13ad8601e1ebede90aee13d"


def setup(root,ctrl,graph):
    runner.policy=policy
    runner.init(root,ctrl,graph)


def gather(job):
    from train_discard_horizon import _INCUMBENT
    mode,seed,i,p=job
    lineup=standard.ORDERS[i%6]
    sim=Simulation(seed,runner.seats_for(_INCUMBENT,seed,p,lineup,mode=="strict"),resource_observers=True)
    g=sim.game
    rows=[]
    seen=set()
    for _ in range(20000):
        if g.winner is not None:break
        bot,v=sim.decision();a=bot.choose(v)
        # Use at most one real deterministic afterstate per action family and turn.
        key=(v.turn,a.kind)
        if (v.seat==p and v.offer is None and v.phase=="main" and 14<=v.turn<165
            and max(v.scores)<9 and a.kind in KINDS and key not in seen):
            seen.add(key)
            row=state_vector(v,advance(initial(v),v.seat,v.board,a))
            rows.append([v.turn,a.kind,[round(x,7) for x in row]])
        sim.advance(a)
    assert g.winner is not None
    return [mode,seed,p,int(g.winner==p),g.score(p,True),rows]


def arrange(rows):
    x=[];y=[];w=[]
    for row in rows:
        _,_,_,won,vp,states=row
        if not states:continue
        for t,k,v in states:
            x.append(v);y.append(won);w.append(1/len(states))
    return np.asarray(x),np.asarray(y),np.asarray(w)


def logit(x,y,w,lam):
    # Scale by RMS on the training set only. Tiny regularized IRLS with an
    # explicit intercept; public checkpoints store descaled coefficients.
    scale=np.maximum(.12,np.sqrt(np.average(x*x,axis=0,weights=w)))
    z=x/scale
    b=np.zeros(z.shape[1])
    penalty=np.eye(z.shape[1])*lam*w.sum();penalty[0,0]=0
    for _ in range(22):
        yz=np.clip(z@b,-16,16)
        p=1/(1+np.exp(-yz))
        d=w*np.maximum(.003,p*(1-p))
        b+=np.linalg.solve(z.T@(z*d[:,None])+penalty, z.T@(w*(y-p))-penalty@b)
    return b/scale


def metric(x,y,w,coeff):
    p=1/(1+np.exp(-np.clip(x@coeff,-16,16)))
    return dict(brier=float(np.average((p-y)**2,weights=w)),
                logloss=float(np.average(-y*np.log(p)-(1-y)*np.log1p(-p),weights=w)),
                prediction=float(np.average(p,weights=w)),actual=float(np.average(y,weights=w)))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes()
    assert sha256(raw).hexdigest()==PIN
    control=json.loads(raw)
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    jobs=[(m,seed+i,i,s) for m,seed in (("mixed",17407000),("strict",17408000))
          for i in range(90) for s in range(4)]
    if not a.data.exists():
        with ProcessPoolExecutor(max_workers=a.workers,initializer=setup,initargs=(str(a.pages/"runtime"),control,graph)) as pool:
            rows=list(pool.map(gather,jobs,chunksize=2))
        save(a.data,rows)
    else:rows=json.loads(a.data.read_text())
    assert [(r[0],r[1],r[2]) for r in rows]==[(m,s,f) for m,s,_,f in jobs]
    # Held every fifth BOARD in each regime, not every fifth state or seat.
    tr=[r for r in rows if r[1]%5!=0]
    he=[r for r in rows if r[1]%5==0]
    tx,ty,tw=arrange(tr)
    hx,hy,hw=arrange(he)
    full=logit(tx,ty,tw,.028)
    small=np.pad(logit(tx[:,:COMMON],ty,tw,.028),(0,len(FEATURES)-COMMON))
    shuffled=[]
    rng=Random(17408099)
    for mode in ("mixed","strict"):
        subset=[r for r in tr if r[0]==mode]
        outcomes=[r[3] for r in subset]
        rng.shuffle(outcomes)
        shuffled.extend([r[:3]+[target]+r[4:] for r,target in zip(subset,outcomes)])
    xx,yy,ww=arrange(shuffled)
    noise=logit(xx,yy,ww,.028)
    heads={"dense":full,"score":small,"shuffled":noise}
    details={}
    for label,c in heads.items():
        details[label]={"weights":[round(float(v),9) for v in c],"all":metric(hx,hy,hw,c)}
        for mode in ("mixed","strict"):
            x,y,w=arrange([r for r in he if r[0]==mode])
            details[label][mode]=metric(x,y,w,c)
    report=dict(incumbent=CONTROL,incumbent_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
                feature_names=FEATURES,source_seeds=[17407000,17408000],source_boards_per_regime=90,
                train_games=len(tr),held_games=len(he),train_snapshots=len(ty),held_snapshots=len(hy),heads=details,
                dense_beats_both=all(details["dense"][s]["brier"]<min(details["score"][s]["brier"],
                                    details["shuffled"][s]["brier"]) for s in ("all","mixed","strict")))
    save(a.output,report)
    print({k:{s:v[s]["brier"] for s in ("all","mixed","strict")} for k,v in details.items()},report["dense_beats_both"],flush=True)

if __name__=="__main__":
    main()
