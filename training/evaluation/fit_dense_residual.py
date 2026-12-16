"""Fit causal action filtering on exact incumbent state continuations."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import numpy as np

from fit_dense_value import CONTROL,PIN
from planning_dense_value import FEATURES,read
from planning_dense_residual import DIRECTIONS,eligible,policy,prior_move
from run import Simulation
from survey_midgame_branches import snapshot,branch
import train_discard_horizon as runner
from train_planning_v2 import save
import validate_strong as standard

MASKS=(0x6F3AB09D,0x5E4C928B)
SOURCES=((17507000,48,"mixed","fit"),(17508000,48,"strict","fit"),
         (17509000,36,"mixed","held"),(17510000,36,"strict","held"))
PRIOR=None


def init(root,control,graph,prior):
    global PRIOR
    PRIOR=read(prior)
    runner.policy=policy
    runner.init(root,control,graph)


def collect(job):
    from train_discard_horizon import _INCUMBENT
    seed,i,p,mode,fold=job
    strict=mode=="strict"
    sim=Simulation(seed,runner.seats_for(_INCUMBENT,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    game=sim.game
    rng=Random(seed*4+p+0x1798CF)
    seen=set()
    offers=0;case=None
    for _ in range(20000):
        if game.winner is not None:break
        bot,v=sim.decision()
        lock=bool(getattr(bot,"cert_queue",()) and bot.cert_turn==v.turn and bot.cert_queue[0] in v.actions)
        a=bot.choose(v)
        if v.seat==p and v.turn not in seen and eligible(bot,v,a,lock):
            d=prior_move(bot,v,a,PRIOR)
            if d:
                seen.add(v.turn);offers+=1
                if rng.randrange(offers)==0:
                    alt,x,margin,base,delta=d
                    game.validate(alt)
                    case=(snapshot(sim),v.turn,a,alt,x,margin,base,delta)
        sim.advance(a)
    assert game.winner is not None
    row=dict(seed=seed,seat=p,order=i%6,mode=mode,fold=fold,opportunities=offers)
    if case:
        state,turn,a,alt,x,margin,base,delta=case
        tapes=[(seed*4+p)^m for m in MASKS]
        row["case"]=dict(turn=turn,anchor=[a.kind,a.args],proposal=[alt.kind,alt.args],features=x,
                     margin=margin,prior_base=base,prior_delta=delta,
                     outcomes=[[t,branch(state,a,t,p),branch(state,alt,t,p)] for t in tapes])
    return row


def label(r):
    outcomes=r["case"]["outcomes"]
    return sum(b[0]-a[0] for _,a,b in outcomes)/len(outcomes)


def fit(xs,ys,weights,reg):
    scale=np.maximum(.20,np.sqrt(np.average(xs*xs,axis=0,weights=weights)))
    z=xs/scale
    penalty=np.eye(z.shape[1])*weights.sum()*reg
    penalty[0,0]=1e-8
    return (np.linalg.solve(z.T@(z*weights[:,None])+penalty,z.T@(weights*ys))/scale)


def metrics(rows,pred,threshold):
    sel=[r for r,s in zip(rows,pred) if s>threshold]
    nets=[sum(r["case"]["outcomes"][j][2][0]-r["case"]["outcomes"][j][1][0] for r in sel) for j in (0,1)]
    return dict(cases=len(rows),selected=len(sel),tape_nets=nets,
                pair_mean=sum(nets)/max(1,2*len(sel)),
                regret_per_opportunity=sum(nets)/max(1,2*len(rows)),
                realized_cells=len({(r["seat"],r["order"]) for r in sel}))


def main():
    a=ArgumentParser(description=__doc__)
    for arg in ("pages","output","data"):a.add_argument("--"+arg,type=Path,required=True)
    a.add_argument("--workers",type=int,default=7)
    a=a.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes()
    assert sha256(raw).hexdigest()==PIN
    ctl=json.loads(raw)
    previous=Path("experiments/challengers/153/challenger-153-dense-value.json").read_bytes()
    prior_report=json.loads(previous)
    prior=prior_report["fit_configs"]["dense-strong"]["dense_value"]
    cat={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    jobs=[(b+i,i,p,m,f) for b,n,m,f in SOURCES for i in range(n) for p in range(4)]
    if not a.data.exists():
        with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                                 initargs=(str(a.pages/"runtime"),ctl,graph,prior)) as pool:
            rows=[]
            for j,r in enumerate(pool.map(collect,jobs,chunksize=2),1):
                rows.append(r)
                if j%96==0: print("Source games completed",j,"of",len(jobs),flush=True)
        save(a.data,rows)
    else:rows=json.loads(a.data.read_text())
    assert len(rows)==len(jobs) and all((r["seed"],r["seat"],r["mode"],r["fold"])==(z[0],z[2],z[3],z[4]) for r,z in zip(rows,jobs))
    summary={}
    for _,_,mode,fold in SOURCES:
        rs=[r for r in rows if (r["mode"],r["fold"])==(mode,fold)]
        cells=Counter((r["seat"],r["order"]) for r in rs)
        assert len(cells)==24 and len(set(cells.values()))==1
        cases=[r for r in rs if "case" in r]
        summary[fold+"_"+mode]=dict(source_games=len(rs),eligible=len(cases),
            opportunities=sum(r["opportunities"] for r in rs),planned_per_cell=min(cells.values()),
            **metrics(cases,[1.]*len(cases),0.))
    train=[r for r in rows if r["fold"]=="fit" and "case" in r]
    held=[r for r in rows if r["fold"]=="held" and "case" in r]
    x=np.asarray([r["case"]["features"] for r in train]);y=np.asarray([label(r) for r in train])
    w=np.asarray([.75 if r["mode"]=="strict" else 1. for r in train])
    # Choose regularization and thresholds on split fit boards only; held cannot switch the selected profile.
    tune=np.asarray([r["seed"]%4==0 for r in train])
    if np.sum(tune)<8 or np.sum(~tune)<20:raise ValueError("Too few paired states to fit")
    profiles={}
    for reg in (.025,.10,.35):
        coeff=fit(x[~tune],y[~tune],w[~tune],reg)
        tune_rows=[r for i,r in enumerate(train) if tune[i]]
        for thresh in (-.025,.025,.065):
            s=metrics(tune_rows,x[tune]@coeff,thresh)
            profiles[(reg,thresh)]=s
    chosen=max(profiles,key=lambda k:(profiles[k]["selected"]>=8,
             profiles[k]["regret_per_opportunity"],profiles[k]["pair_mean"],k))
    coeff=fit(x,y,w,chosen[0])
    h={}
    for mode in ("mixed","strict"):
        rs=[r for r in held if r["mode"]==mode]
        vals=np.asarray([r["case"]["features"] for r in rs])
        h[mode]=metrics(rs,vals@coeff if len(rs) else [],chosen[1])
        h[mode]["prior_mean"]=metrics(rs,[1.]*len(rs),0.)["regret_per_opportunity"]
    qualifies=(all(m["selected"]>=12 and m["realized_cells"]>=8 and min(m["tape_nets"])>=0
                   and m["regret_per_opportunity"]>=m["prior_mean"] for m in h.values())
               and h["mixed"]["regret_per_opportunity"]>0)
    report=dict(incumbent=CONTROL,incumbent_config=ctl,incumbent_config_sha256=PIN,
        graph_sha256=sha256(graph).hexdigest(),prior_report_sha256=sha256(previous).hexdigest(),prior=prior,
        sources=SOURCES,summary=summary,held_results=h,eligible_profile=qualifies,
        feature_names=["bias","prior_delta","champion_score_gap",*FEATURES,*[":".join(d) for d in DIRECTIONS]],
        coefficients=[round(float(q),9) for q in coeff],threshold=chosen[1],reg=chosen[0],
        fit_profiles={f"{k[0]}:{k[1]}":v for k,v in profiles.items()})
    save(a.output,report)
    print(summary,h,"eligible",qualifies,flush=True)

if __name__=="__main__":
    main()
