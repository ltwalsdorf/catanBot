"""Discover legal moves on one random stream, fit only to independent replication."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from collect_public_afterstate_menus import census_job, replay, schedule, stable
from collect_search_teacher import init
from fit_dense_value import CONTROL,PIN
from simulator import Action
from train_coverage_first_rank import write_raw
from train_distinct_turn_plans import memory
from train_expert_disagreement import branch
from train_planning_v2 import save
from train_shared_afterstate_rank import vector, BASE, EXTRA, INTERACTIONS

DISCOVERY,REPLICATE,HOLD=3,5,5
CAP=5
MARGIN=.035
RIDGE=.35


def key(r, stream, i):
    return int(stable("replicated-teacher-v1", r["seed"], r["seat"], r["strict"],
                      r["step"], stream, i)[:15],16)


def shortlist(discovery, token):
    """One winner of the discovery contest plus hash-sampled comparator if possible."""
    wins=np.array(discovery)[:,:,0].sum(axis=0)
    order=sorted(range(1,len(wins)),key=lambda i:(-wins[i],stable(token,"tie",i)))
    winner=order[0]
    others=order[1:]
    return [winner]+([min(others,key=lambda i:stable(token,"control",i))] if others else [])


def score(sim, memo, moves, row, stream, n, indices):
    return [[branch(sim,memo,moves[j],key(row,stream,i),row["seat"]) for j in indices]
            for i in range(n)]


def rollout(task):
    r, models=task
    sim,p=replay(r)
    moves=[Action(k,tuple(v)) for k,v in (a["move"] for a in p["actions"])]
    memo=memory(sim)
    row={**r,"position":p}
    if models is None:
        q=score(sim,memo,moves,r,"discover",DISCOVERY,range(len(moves)))
        idx=[0,*shortlist(q,r["menu_sha256"])]
        return {**row,"discovery":q,"indices":idx,
                "replication":score(sim,memo,moves,r,"replicate",REPLICATE,idx)}
    picks={k:choose(p,m) for k,m in models.items()}
    idx=sorted({0,*picks.values()})
    return {**row,"picks":picks,"indices":idx,"hold":score(sim,memo,moves,r,"hold",HOLD,idx)}


def fit(rows,context):
    x,y,w=[],[],[]
    count=Counter(r["strict"] for r in rows)
    for r in rows:
        acts=r["position"]["actions"]
        d=np.array(r["replication"])[:,:,0]
        targets=(d[:,1:]-d[:,:1]).mean(axis=0)
        for j,t in zip(r["indices"][1:],targets,strict=True):
            x.append(vector(acts[j],acts[0],context))
            y.append(t)
            w.append(1/(len(targets)*count[r["strict"]]))
    x,y,w=map(np.asarray,(x,y,w))
    scale=np.maximum(.08,np.sqrt(np.average(x*x,axis=0,weights=w)))
    z=x/scale
    params=np.linalg.solve((z*w[:,None]).T@z/w.sum()+RIDGE*np.eye(z.shape[1]),z.T@(w*y)/w.sum())
    return dict(context=context,features=list(BASE)+([*EXTRA,*(f"{a}*{b}" for a,b in INTERACTIONS)]
                if context else []),scale=scale.tolist(),weights=params.tolist(),margin=MARGIN)


def choose(p,m):
    a,*alts=p["actions"]
    values=np.array([vector(b,a,m["context"]) for b in alts])/m["scale"]@np.array(m["weights"])
    j=int(np.argmax(values))
    return j+1 if values[j]>=m["margin"] else 0


def audit_fit(rows):
    out={}
    for strict in (False,True):
        rows2=[r for r in rows if r["strict"]==strict]
        result=Counter()
        for r in rows2:
            d=np.array(r["discovery"])[:,:,0]
            q=np.array(r["replication"])[:,:,0]
            gain=int((q[:,1]-q[:,0]).sum())
            found=int((d[:,r["indices"][1]]-d[:,0]).sum())
            result["menus"]+=1
            result["winner_discovery_delta"]+=found
            result["winner_replication_delta"]+=gain
            result["discovery_positive"]+=found>0
            result["replicated_positive"]+=found>0 and gain>0
            result["replicated_negative"]+=gain<0
            if len(r["indices"])>2:
                result["placebo_matched_menus"]+=1
                result["winner_minus_placebo_replication"]+=int((q[:,1]-q[:,2]).sum())
        out[str(strict).lower()]=dict(result)
    return out


def audit_held(rows):
    out={}
    for strict in (False,True):
        result={"n":0,"incumbent":0,"compact":0,"context":0,"compact_edits":0,"context_edits":0}
        for r in rows:
            if r["strict"]!=strict:
                continue
            y=np.array(r["hold"])[:,:,0]
            result["n"]+=len(y)
            result["incumbent"]+=int(y[:,0].sum())
            for k,i in r["picks"].items():
                result[k+"_edits"]+=i!=0
                result[k]+=int(y[:,r["indices"].index(i)].sum())
        out[str(strict).lower()]=result
    return out


def run_pool(pool, fn, rows, tag):
    out=[]
    for i,r in enumerate(pool.map(fn,rows),1):
        out.append(r)
        if i%24==0:
            print(tag,i,len(rows),flush=True)
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=34847000)
    p.add_argument("--boards",type=int,default=24)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 6<=a.boards<=120 or a.boards%6:
        p.error("Use complete six-board rotations")
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champion=(docs/cat[CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champion).hexdigest()!=PIN:
        raise ValueError("Wrong incumbent")
    meta=dict(seed=a.seed,boards=a.boards,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
              champion=PIN,graph=sha256(graph).hexdigest(),simulator=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source=sha256(Path(__file__).read_bytes()).hexdigest(),cap=CAP,tapes=[DISCOVERY,REPLICATE,HOLD],
              ridge=RIDGE,margin=MARGIN)
    census={}
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champion),graph)) as pool:
        for fold,shift in (("fit",0),("hold",2000)):
            jobs=[(a.seed+i+shift,i%6,seat,strict) for i in range(a.boards)
                  for seat in range(4) for strict in (False,True)]
            census[fold]=run_pool(pool,census_job,jobs,fold+" census")
        counts,planned=schedule(census)
        for k,rows in planned.items():
            caps=Counter()
            planned[k]=[]
            for r in rows:
                j=(r["strict"],r["slot"])
                if caps[j]<CAP:
                    planned[k].append(r)
                    caps[j]+=1
        hashes={}
        for k,data in (("census",census),("plan",planned)):
            hashes[k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),data)
        print("plan frozen", {k:len(v) for k,v in planned.items()},flush=True)
        fit_rows=run_pool(pool,rollout,[(r,None) for r in planned["fit"]],"fit")
        hashes["fit"]=write_raw(a.output.with_suffix(".fit.json.gz"),fit_rows)
        models={k:fit(fit_rows,v) for k,v in (("compact",False),("context",True))}
        model_path=a.output.with_suffix(".model.json")
        save(model_path,models)
        hashes["model"]=sha256(model_path.read_bytes()).hexdigest()
        print("fit frozen",hashes["model"],flush=True)
        hold_rows=run_pool(pool,rollout,[(r,models) for r in planned["hold"]],"hold")
        hashes["hold"]=write_raw(a.output.with_suffix(".hold.json.gz"),hold_rows)
    fit_stats,held=audit_fit(fit_rows),audit_held(hold_rows)
    branches=sum(len(t) for rows,streams in ((fit_rows,("discovery","replication")),
                 (hold_rows,("hold",))) for r in rows for s in streams for t in r[s])
    report=dict(meta=meta,hashes=hashes,counts=counts,positions={k:len(v) for k,v in planned.items()},
                branches=branches,fit=fit_stats,held=held,prospective_full_game_wins=None,
                diagnostic_pass=all(x["context_edits"]>=8 and x["context"]>max(x["incumbent"],x["compact"])
                                    for x in held.values()))
    save(a.output,report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
