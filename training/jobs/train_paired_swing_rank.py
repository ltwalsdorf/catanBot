"""Train a legal economic ranker from rescue, spoil and unchanged outcomes."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
from train_expert_disagreement import fit, predict
import train_joint_project_gap_rank as ref
from train_planning_v2 import save

BASE=45347000
TAPES=10
BOARDS=72
MARGIN=.04
CORPUS=(414,423,429,433)
CORE=ref.core


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    with gzip.open(p) as f:
        return json.load(f)


def corpus():
    rows=[]
    provenance={}
    held=set()
    seen=set()
    tapes=set()
    for n in CORPUS:
        d=Path(f"experiments/challengers/{n}")
        path=d/"paired.fit-labels.json.gz"
        fitdata=read(path)
        fitboards={r["seed"] for r in fitdata}
        if seen & fitboards:
            raise ValueError("Training cohorts overlap")
        seen.update(fitboards)
        held.update(r["seed"] for r in read(d/"paired.hold-census.json.gz"))
        provenance[str(n)]=[str(path),digest(path),len(fitdata)]
        for r in fitdata:
            p=r["position"]
            if len(p["x"])!=23 or len(p["tapes"])!=len(p["rollouts"]):
                raise ValueError("Incompatible feature or outcome format")
            t=set(p["tapes"])
            if len(t)!=len(p["tapes"]) or t & tapes:
                raise ValueError("Duplicate training tape")
            tapes.update(t)
        rows.extend(fitdata)
    if seen & held or (seen|held) & set(range(BASE,BASE+BOARDS)):
        raise ValueError("Reused holdout boards")
    return rows,provenance,tapes


def classes(p):
    counts=np.zeros(3)
    for a,b in p["rollouts"]:
        if not (a[0] in (0,1) and b[0] in (0,1)):
            raise ValueError("Invalid terminal win indicator")
        counts[1+b[0]-a[0]]+=1
    return counts/counts.sum()


def prob(logits):
    e=np.exp(logits-np.max(logits,axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)


def fit_models(rows):
    ridge=fit(rows)
    p=[r["position"] for r in rows]
    x=(np.asarray([r["x"] for r in p])-ridge["center"])/ridge["scale"]
    z=np.c_[np.ones(len(x)),x]
    y=np.asarray([classes(r) for r in p])
    w=np.zeros((z.shape[1],3))
    reg=np.full_like(w,.18)
    reg[0,:]=.01
    for _ in range(600):
        w-=.09*(z.T@(prob(z@w)-y)/len(z)+reg*w)
    return dict(ridge=ridge,softmax=w.tolist(),null=y.mean(axis=0).tolist())


def forecast(model,x):
    r=model["ridge"]
    z=np.r_[1.,(np.asarray(x)-r["center"])/r["scale"]]
    return prob(z@np.asarray(model["softmax"]))


def metrics(rows,m):
    out={}
    for strict in (False,True):
        strata=defaultdict(list)
        for r in rows:
            if r["strict"]==strict:
                strata[r["bucket"]].append(r)
        q=dict(menus=0,pairs=0,exclusive=0,ridge_edits=0,softmax_edits=0,matched_edits=0,
               wins={h:[0,0] for h in ("anchor","always","ridge","matched","softmax")},ridge_mse=0.,
               softmax_mse=0.,brier=0.,null_brier=0.)
        for rs in strata.values():
            rid=[predict(m["ridge"],r["position"]["x"]) for r in rs]
            p=[forecast(m,r["position"]["x"]) for r in rs]
            exp=[v[2]-v[0] for v in p]
            soft={i for i,g in enumerate(exp) if g>=MARGIN}
            match=set(sorted(range(len(rs)),key=lambda i:(-rid[i],i))[:len(soft)])
            q["exclusive"]+=len(soft-match)
            q["softmax_edits"]+=len(soft)
            q["matched_edits"]+=len(match)
            for i,r in enumerate(rs):
                labels=r["position"]["rollouts"]
                y=classes(r["position"])
                q["menus"]+=1
                q["pairs"]+=len(labels)
                q["ridge_edits"]+=int(rid[i]>=MARGIN)
                q["ridge_mse"]+=float((rid[i]-(y[2]-y[0]))**2)
                q["softmax_mse"]+=float((exp[i]-(y[2]-y[0]))**2)
                q["brier"]+=float(np.sum((p[i]-y)**2))
                q["null_brier"]+=float(np.sum((np.asarray(m["null"])-y)**2))
                for j,(a,b) in enumerate(labels):
                    half=int(j>=len(labels)//2)
                    for h,edit in dict(anchor=False,always=True,ridge=rid[i]>=MARGIN,
                                       matched=i in match,softmax=i in soft).items():
                        q["wins"][h][half]+=(b if edit else a)[0]
        for key in ("ridge_mse","softmax_mse","brier","null_brier"):
            q[key]/=max(1,q["menus"])
        out[str(int(strict))]=q
    return out


def clears(out):
    return all(q["exclusive"]>=4 and
               sum(q["wins"]["softmax"])>=max(sum(w) for h,w in q["wins"].items() if h!="softmax")+2
               and all(s>=max(a,b) for s,a,b in zip(q["wins"]["softmax"],q["wins"]["anchor"],q["wins"]["matched"],strict=True))
               for q in out.values())


def jobs():
    return [(BASE+i,i%6,p,s) for i in range(BOARDS) for p in range(4) for s in (False,True)]


def pins():
    d=Path("docs")
    cat={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    champ,graph=[(d/cat[k]["path"]).read_bytes() for k in (CORE.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=CORE.PIN:
        raise ValueError("Wrong incumbent")
    return (str(d/"runtime"),json.loads(champ),graph),dict(champion=CORE.PIN,
        graph=sha256(graph).hexdigest(),simulator=digest(Path("simulator.py")),job=digest(Path(__file__)))


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--output",type=Path,required=True)
    a.add_argument("--workers",type=int,default=7)
    arg=a.parse_args()
    dest=arg.output
    dest.parent.mkdir(parents=True,exist_ok=True)
    data,prov,_=corpus()
    model=fit_models(data)
    mp=dest.with_suffix(".model.json")
    save(mp,model)
    init,pin=pins()
    report=dict(seed=BASE,boards=BOARDS,tapes=TAPES,menus=len(data),provenance=prov,pins=pin,
                base=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                files={"model":digest(mp)},gate=False)
    with ProcessPoolExecutor(arg.workers,initializer=CORE.core.init,initargs=init) as pool:
        census=list(pool.map(ref.census,jobs(),chunksize=2))
        report["files"]["census"]=CORE.write_raw(dest.with_suffix(".census.json.gz"),census)
        report["coverage"]=ref.coverage(census)
        picked=ref.select(census,"hold")
        print(report["coverage"],len(picked),flush=True)
        if picked:
            held=list(pool.map(ref.label,((r,TAPES) for r in picked),chunksize=1))
            report["files"]["labels"]=CORE.write_raw(dest.with_suffix(".labels.json.gz"),held)
            report["result"]=metrics(held,model)
            report["gate"]=clears(report["result"])
    report["decision"]=("Queue 1008-game benchmark" if report["gate"] else
                        "Three-class ranker did not clear the paired diagnostic" if picked else "Insufficient coverage")
    save(dest,report)
    print(report["decision"],report.get("result"),flush=True)


if __name__=="__main__":
    main()
