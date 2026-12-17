"""Learn paired terminal value beyond predicted exact closure."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from train_planning_v2 import save

FEATURES=("closure","own_project_gain","expected_buyer_project_gain","own_minus_buyer_vp",
          "buyer_vp","buyer_cards","anchor_counter")
RIDGE=.3
MARGIN=.01


def examples(rows):
    out=[]
    for r in rows:
        menu=r["menu"]
        if menu is None or menu["anchor_reject"]:
            continue
        a=menu["arms"]
        x=menu["features"]
        features=[menu["probability"],x[6],x[5],x[7]-x[8],x[8],x[1],
                  int(a["incumbent"]["action"][0]=="counter")]
        tapes=np.array([[p[0]-i[0],p[0]-j[0]] for p,i,j in
                        zip(a["premium"]["labels"],a["incumbent"]["labels"],a["reject"]["labels"],strict=True)])
        if tapes.shape!=(8,2):
            raise ValueError("Expected complete paired rolls")
        out.append(dict(seed=r["seed"],seat=r["seat"],strict=r["strict"],features=features,tapes=tapes))
    return out


def matrix(rows):
    x=np.array([r["features"] for r in rows])
    y=np.array([r["tapes"].mean(axis=0) for r in rows])
    return x,y


def fit(rows,kind):
    x,y=matrix(rows)
    if kind=="closure_only":
        x=x[:,:1]
    center=x.mean(axis=0)
    scale=np.maximum(x.std(axis=0),.05)
    z=(x-center)/scale
    coef=np.linalg.solve(z.T@z/len(z)+RIDGE*np.eye(z.shape[1]),z.T@y/len(z))
    return dict(center=center.tolist(),scale=scale.tolist(),coef=coef.tolist(),intercept=y.mean(axis=0).tolist())


def predict(rows,model,kind):
    x,_=matrix(rows)
    if kind=="closure_only":
        x=x[:,:1]
    return ((x-model["center"])/model["scale"])@model["coef"]+model["intercept"]


def summarize(rows,p):
    _,y=matrix(rows)
    chosen=np.min(p,axis=1)>=MARGIN
    selected=[r for r,ok in zip(rows,chosen) if ok]
    paired=np.array([r["tapes"] for r in selected]) if selected else np.zeros((1,8,2))
    return dict(contexts=len(rows),edits=len(selected),edited_boards=len({r["seed"] for r in selected}),
                mse=np.mean((p-y)**2,axis=0).tolist(),neutral_mse=np.mean(y*y,axis=0).tolist(),
                effect=paired.mean(axis=(0,1)).tolist(),tape_halves=[paired[:,j:j+4,:].mean(axis=(0,1)).tolist() for j in (0,4)])


def panels(rows,p):
    return {name:summarize([r for r in rows if r["strict"]==strict],p[[r["strict"]==strict for r in rows]])
            for name,strict in (("ordinary",False),("strict",True))}


def cross_fit(rows,kind):
    folds={}
    for strict in (False,True):
        for i,seed in enumerate(sorted({r["seed"] for r in rows if r["strict"]==strict})):
            folds[seed]=i%6
    p=np.zeros((len(rows),2))
    for i in range(6):
        test=[j for j,r in enumerate(rows) if folds[r["seed"]]==i]
        train=[r for r in rows if not r["strict"] and folds[r["seed"]]!=i]
        if test:
            p[test]=predict([rows[j] for j in test],fit(train,kind),kind)
    return panels(rows,p)


def read(path,seed):
    report=json.loads(path.read_bytes())
    raw=path.with_suffix(".labels.json.gz").read_bytes()
    if sha256(raw).hexdigest()!=report["dataset_sha256"] or report["seed"]!=seed:
        raise ValueError("Unexpected cohort")
    rows=json.loads(gzip.decompress(raw))
    return report,rows


def main():
    ap=ArgumentParser(description=__doc__)
    for k in ("development","fresh","output"):
        ap.add_argument("--"+k,type=Path,required=True)
    a=ap.parse_args()
    d,drows=read(a.development,30847000)
    f,frows=read(a.fresh,30947000)
    if {r["seed"] for r in drows}&{r["seed"] for r in frows} or d["fit_sha256"]!=f["fit_sha256"] or d["cutoff"]!=f["cutoff"]:
        raise ValueError("Incompatible cohorts")
    train,test=examples(drows),examples(frows)
    arms={}
    for kind in ("closure_only","full"):
        weights=fit([r for r in train if not r["strict"]],kind)
        ps=predict(test,weights,kind)
        arms[kind]=dict(model=weights,cv=cross_fit(train,kind),fresh=panels(test,ps),
                        scores=[dict(seed=r["seed"],seat=r["seat"],strict=r["strict"],p=p.tolist()) for r,p in zip(test,ps)])
    guarded=arms["full"]["fresh"]
    ordinary=guarded["ordinary"]
    strict=guarded["strict"]
    cv=arms["full"]["cv"]["ordinary"]
    passed=(cv["edited_boards"]>=8 and np.min(cv["tape_halves"])>=0 and
        ordinary["edited_boards"]>=8 and np.min(ordinary["tape_halves"])>0 and
        min(np.asarray(ordinary["neutral_mse"])-ordinary["mse"])>0 and
        min(np.asarray(arms["closure_only"]["fresh"]["ordinary"]["mse"])-ordinary["mse"])>0 and
        strict["edited_boards"]>=8 and np.min(strict["tape_halves"])>=-.02)
    result=dict(development_sha256=d["dataset_sha256"],fresh_sha256=f["dataset_sha256"],
        closure_sha256=f["fit_sha256"],features=FEATURES,target=["premium_vs_incumbent","premium_vs_reject"],
        margin=MARGIN,ridge=RIDGE,arms=arms,
        decision="eligible for distinct full-game screen only" if passed else "no robust terminal ranking signal")
    save(a.output,result)
    print(json.dumps(dict(decision=result["decision"],
           panels={k:{t:v[t] for t in ("cv","fresh")} for k,v in arms.items()}),indent=2))


if __name__=="__main__":
    main()
