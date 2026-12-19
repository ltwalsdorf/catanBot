"""Prospectively stratify maritime city/town forks and measure actual rival claims."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from board import NEIGHBORS
from simulator import Action
from train_competing_project_rank import dice,memory,prior,sampled_future,write_raw
from train_maritime_point_choice import collect,trace
from train_planning_v2 import save

SEED=41447000
TAPES={"fit":5,"hold":8}
CAP={"fit":12,"hold":12}
FLOOR=6


def stratum(r):
    return int(r["position"]["x"][-2]>0)


def groups(rows):
    return {(b,t):[r for r in rows if r["strict"]==b and r["position"] and stratum(r)==t]
            for b in (False,True) for t in (0,1)}


def schedule(cells,cap):
    return [g[i*len(g)//min(cap,len(g))] for g in cells.values() for i in range(min(cap,len(g)))]


def branch(s,seq,key,seat,goal):
    sim=deepcopy(s,memory(s))
    g=sim.game
    g.dice=dice(key ^ 0x729E4)
    sampled_future(g,key ^ 0x865BC)
    initial_turn=g.turn
    site=goal.args[0]
    blocked={site,*NEIGHBORS[site]}
    claimed=any(m==goal for m in seq)
    rival=False
    for m in seq:
        assert g.actor==seat and g.turn==initial_turn and g.winner is None
        g.validate(m)
        sim.advance(m)
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),int(claimed),int(rival),g.turn]
        bot,v=sim.decision()
        m=bot.choose(v)
        if v.turn<initial_turn+4:
            if v.seat==seat and m==goal:
                claimed=True
            if v.seat!=seat and m.kind=="settlement" and m.args[0] in blocked:
                rival=True
        sim.advance(m)
    raise ValueError("Unfinished branch")


def label(args):
    r,n=args
    p,s=trace(r,r["position"])
    unpack=lambda m:Action(m[0],tuple(m[1]))
    plans=[[unpack(a) for a in q["actions"]] for q in p["plans"]]
    un=((r["seed"]*8+2*r["seat"]+r["strict"])*20000+p["step"])*16
    keys=list(range(un,un+n))
    return {**r,"keys":keys,"outcomes":[[branch(s,seq,k,r["seat"],plans[1][-1]) for seq in
              ([unpack(p["anchor"])],*plans)] for k in keys]}


def fit(rows):
    # Board-disjoint strata are equally weighted here; select a rule shared by both trading styles.
    def choose(w):
        style=[]
        for strict in (False,True):
            block=[r for r in w if r["strict"]==strict]
            z=np.asarray([[[b[0]-a[0],c[0]-a[0]] for a,b,c in r["outcomes"]] for r in block])
            style.append(z.mean(axis=(0,1)))
        means=np.asarray(style)
        robust=means.min(axis=0)
        ix=int(np.argmax(robust))
        return dict(action=ix+1 if robust[ix]>=.035 else 0,gain=means.tolist())
    return {"pooled":choose(rows),**{str(t):choose([r for r in rows if stratum(r)==t]) for t in (0,1)}}


def metrics(rows,model,cells):
    out={}
    for b in (False,True):
        for t in (0,1):
            c=Counter()
            for r in rows:
                if r["strict"]!=b or stratum(r)!=t:
                    continue
                c["menus"]+=1
                picks=dict(anchor=0,city=1,settlement=2,contest_only=2*t,
                           pooled=model["pooled"]["action"],stratified=model[str(t)]["action"])
                for tape in r["outcomes"]:
                    c["games"]+=1
                    for k,j in picks.items():
                        win,built,rival,_=tape[j]
                        c[k]+=win
                        c[k+"_built"]+=built
                        c[k+"_rival_claim"]+=rival
            out[f"{int(b)}:{t}"]=dict(c)
    rates={}
    for b in (False,True):
        cs=[out[f"{int(b)}:{t}"] for t in (0,1)]
        prevalence=[len(cells[b,t]) for t in (0,1)]
        rates[str(int(b))]={k:sum(w*g[k]/g["games"] for w,g in zip(prevalence,cs,strict=True))/
                            sum(prevalence) for k in ("anchor","city","settlement","contest_only","pooled","stratified")}
    return dict(cells=out,prevalence_weighted=rates)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--boards",type=int,default=168)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<=600 or a.boards%6:
        p.error("Use complete order blocks")
    docs=Path("docs")
    catalog={k["id"]:k for k in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/catalog[k]["path"]).read_bytes() for k in (prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=prior.PIN:
        raise ValueError("Wrong champion")
    report=dict(seed=a.seed,boards=a.boards,coverage={},hashes={},passed=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins={k:sha256(z).hexdigest() for k,z in dict(champion=champ,graph=graph,
                      simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes()).items()})
    def raw(k,rows):
        report["hashes"][k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),rows)
    model=None
    with ProcessPoolExecutor(a.workers,initializer=prior.base.init,
                             initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for split,off in (("fit",0),("hold",2000)):
            jobs=[(a.seed+off+i,i%6,s,b) for i in range(a.boards) for s in range(4) for b in (False,True)]
            rows=list(pool.map(collect,jobs,chunksize=4))
            raw(split+".census",rows)
            cells=groups(rows)
            report["coverage"][split]={f"{int(b)}:{t}":len(g) for (b,t),g in cells.items()}
            print(split,report["coverage"][split],flush=True)
            if min(map(len,cells.values()))<FLOOR or (split=="hold" and model is None):
                continue
            labels=list(pool.map(label,((r,TAPES[split]) for r in schedule(cells,CAP[split]))))
            raw(split,labels)
            if split=="fit":
                model=fit(labels)
                path=a.output.with_suffix(".model.json")
                save(path,model)
                report["model_sha256"]=sha256(path.read_bytes()).hexdigest()
            report[split]=metrics(labels,model,cells)
            if split=="hold":
                result=report[split]["prevalence_weighted"]
                report["passed"]=model["0"]["action"]!=model["1"]["action"] and all(
                    g["stratified"]>=max(g[k] for k in ("anchor","pooled","contest_only"))+.015
                    for g in result.values())
    save(a.output,report)
    print(report.get("hold",{}),report["passed"],flush=True)


if __name__=="__main__":
    main()
