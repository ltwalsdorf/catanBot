"""Fit-only grouped calibration, followed by a fresh conditional menu diagnostic."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

import train_replayed_economic_corpus_rank as prev

SEED=48247000
RIDGES=(.65,.20,.05,.02)
FOLDS=5
EXPOSURE=.25
CORPUS_HASH="ada2faf32b59b47cc894902442c372392783f8402fca583f63c436a5a24eea05"


def block(row):
    return int.from_bytes(sha256(str(row["seed"]).encode()).digest()[:4],"big")%FOLDS


def fit(rows,ridge):
    x,y,w=[],[],[]
    counts=Counter(r["study"] for r in rows)
    for r in rows:
        p=r["position"]
        for j,v in enumerate(p["x"],1):
            x.append(v)
            y.append(np.mean([z[j][0]-z[0][0] for z in p["rollouts"]]))
            w.append(1/(counts[r["study"]]*len(p["x"])))
    x,y,w=map(np.asarray,(x,y,w))
    w=w/w.sum()
    scale=np.maximum(.15,np.sqrt(np.sum(w[:,None]*x**2,axis=0)))
    u=x/scale
    beta=np.linalg.solve(u.T@(w[:,None]*u)+ridge*np.eye(u.shape[1]),u.T@(w*y))
    return dict(scale=scale.tolist(),beta=beta.tolist())


def predict(row,model):
    return np.asarray(row["position"]["x"])/model["scale"]@model["beta"]


def calibration(rows):
    grid={}
    for penalty in RIDGES:
        scored=[]
        for f in range(FOLDS):
            tr=[r for r in rows if block(r)!=f]
            te=[r for r in rows if block(r)==f]
            assert not {r["seed"] for r in tr}&{r["seed"] for r in te}
            m=fit(tr,penalty)
            for r in te:
                s=predict(r,m)
                j=int(np.argmax(s))+1
                gain=float(np.mean([z[j][0]-z[0][0] for z in r["position"]["rollouts"]]))
                scored.append((r["strict"],float(s[j-1]),gain))
        cutoff=[]
        values=[]
        edits=[]
        for style in (False,True):
            sample=[(s,g) for t,s,g in scored if t==style]
            hi=max(0.,float(np.quantile([s for s,g in sample],1-EXPOSURE,method="higher")))
            chosen=[g for s,g in sample if s>=hi]
            cutoff.append(hi)
            values.append(sum(chosen)/len(sample))
            edits.append(len(chosen))
        grid[str(penalty)]=dict(cutoffs=cutoff,values=values,edits=edits)
    choice=max(RIDGES,key=lambda p:(min(grid[str(p)]["values"]),sum(grid[str(p)]["values"]),p))
    return dict(grid=grid,ridge=choice,chosen=fit(rows,choice),fixed=fit(rows,RIDGES[0]),
                blocks=[len({r["seed"] for r in rows if block(r)==f}) for f in range(FOLDS)])


def evaluate(rows,model):
    output={}
    for run in (False,True):
        c=Counter()
        group=[r for r in rows if r["strict"]==run]
        scores={name:[float(predict(r,model[name])[0]) for r in group] for name in ("chosen","fixed")}
        cut=model["grid"][str(model["ridge"])]["cutoffs"][int(run)]
        fixed_cut=model["grid"][str(RIDGES[0])]["cutoffs"][int(run)]
        count=sum(s>=cut for s in scores["chosen"])
        rank=sorted(range(len(group)),key=lambda i:(-scores["fixed"][i],i))
        for i,r in enumerate(group):
            p=r["position"]
            for name,choose in dict(natural=False,alternate=True,selected=scores["chosen"][i]>=cut,
                                    fixed=scores["fixed"][i]>=fixed_cut,matched=i in rank[:count]).items():
                c[name+"_edits"]+=int(choose)
                c[name]+=sum(z[choose][0] for z in p["rollouts"])
            c["different_from_matched"]+=int((i in rank[:count])!=(scores["chosen"][i]>=cut))
            c["tapes"]+=len(p["tapes"])
            c["menus"]+=1
        output[str(int(run))]=dict(c)
    return output


def load():
    source=Path("experiments/challengers/462/paired.corpus.json.gz").read_bytes()
    if sha256(source).hexdigest()!=CORPUS_HASH:
        raise ValueError("Prior fit corpus hash changed")
    return json.loads(decompress(source))


def jobs():
    return [(SEED+i,i%6,seat,strict) for i in range(prev.BOARDS) for seat in range(4) for strict in (False,True)]


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    p=a.output
    init,pins=prev.setup()
    history=load()
    assert not {j[0] for j in jobs()} & {r["seed"] for r in history}
    m=calibration(history)
    mpath=p.with_suffix(".model.json")
    prev.save(mpath,m)
    info=dict(seed=SEED,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),pins=pins,
              job=sha256(Path(__file__).read_bytes()).hexdigest(),corpus_hash=CORPUS_HASH,
              history_menus=len(history),files={"model":sha256(mpath.read_bytes()).hexdigest()},
              validation="conditional diagnostic; not a prospective win-rate comparison")
    print(m["ridge"],m["grid"],flush=True)
    with ProcessPoolExecutor(7,initializer=prev.core.core.init,initargs=init) as pool:
        census=list(pool.map(prev.base.census,jobs(),chunksize=2))
        sel=prev.design.select(census,"hold")
        info["files"]["census"]=prev.core.write_raw(p.with_suffix(".census.json.gz"),census)
        info["coverage"]=prev.design.coverage(census)
        if sel:
            rows=list(pool.map(prev.label,((r,prev.TAPES["hold"]) for r in sel)))
            info["files"]["labels"]=prev.core.write_raw(p.with_suffix(".labels.json.gz"),rows)
            info["held"]=evaluate(rows,m)
        print(info.get("held",info["coverage"]),flush=True)
    prev.save(p,info)


if __name__=="__main__":
    main()
