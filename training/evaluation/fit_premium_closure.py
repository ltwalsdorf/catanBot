"""Learn exact closure probability; compare to price, buyer size, and port rate."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from collect_premium_closure import FEATURES
from train_planning_v2 import save

L2=.01


def sigmoid(t):
    return 1./(1.+np.exp(-np.clip(t,-32,32)))


def fit(x,y,w):
    mu=np.average(x,axis=0,weights=w)
    scale=np.sqrt(np.average((x-mu)**2,axis=0,weights=w)).clip(.03)
    a=np.column_stack((np.ones(len(x)),(x-mu)/scale))
    w=w/w.sum()
    pen=np.diag([0]+[L2]*x.shape[1])
    b=np.zeros(a.shape[1])
    for _ in range(30):
        p=sigmoid(a@b)
        h=(a.T*(w*p*(1-p)))@a+pen
        delta=np.linalg.solve(h,a.T@(w*(p-y))+pen@b)
        b-=delta
        if np.linalg.norm(delta)<1e-8:
            break
    return dict(coef=b[1:].tolist(),intercept=float(b[0]),center=mu.tolist(),scale=scale.tolist())


def predict(x,model):
    return sigmoid((x-model["center"])/model["scale"]@model["coef"]+model["intercept"])


def arrays(games):
    x,y,w,contexts,boards=[],[],[],[],[]
    for g in games:
        for i,c in enumerate(g["contexts"]):
            for row in c:
                x.append(row["x"])
                y.append(row["label"][2])
                w.append(1/len(c))
                contexts.append((g["seed"],g["seat"],i))
                boards.append(g["seed"])
    return np.asarray(x),np.asarray(y),np.asarray(w),contexts,np.asarray(boards)


def average_precision(y,p,w):
    ranked=sorted(zip(p,y,w),reverse=True,key=lambda t:t[0])
    hit=total=result=0.
    positive=float(w@y)
    if not positive:
        return None
    i=0
    while i<len(ranked):
        j=i
        newly=mass=0.
        while j<len(ranked) and ranked[j][0]==ranked[i][0]:
            _,out,weight=ranked[j]
            newly+=out*weight
            mass+=weight
            j+=1
        hit+=newly
        total+=mass
        result+=newly/positive*hit/total
        i=j
    return result


def metrics(y,p,w,ctx):
    index={}
    for i,key in enumerate(ctx):
        if key not in index or p[i]>p[index[key]]:
            index[key]=i
    best=sorted(index.values(),key=lambda i:-p[i])
    top=max(1,len(best)//10)
    return dict(brier=float(np.average((y-p)**2,weights=w)),
                log_loss=float(np.average(-y*np.log(p)-(1-y)*np.log1p(-p),weights=w)),
                average_precision=average_precision(y,p,w),
                predicted_mean=float(np.average(p,weights=w)),actual_mean=float(np.average(y,weights=w)),
                top_contexts=top,top_exact=int(y[best[:top]].sum()))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    report=json.loads(a.dataset.read_bytes())
    raw=a.dataset.with_suffix(".labels.json.gz").read_bytes()
    if sha256(raw).hexdigest()!=report["dataset_sha256"] or tuple(report["features"])!=FEATURES:
        raise ValueError("Unverified score data")
    rows=json.loads(gzip.decompress(raw))
    tg=[r for r in rows if not r["hold"] and not r["strict"]]
    hg=[r for r in rows if r["hold"] and not r["strict"]]
    sg=[r for r in rows if r["strict"]]
    if set(r["seed"] for r in tg)&set(r["seed"] for r in hg):
        raise ValueError("Board overlap")
    x,y,w,_,_=arrays(tg)
    positive=report["summary"]["fit"]["positive_contexts"]
    held_positive=report["summary"]["ordinary_hold"]["positive_contexts"]
    out=dict(dataset_sha256=report["dataset_sha256"],features=FEATURES,fit_positive_contexts=positive,
             ordinary_hold_positive_contexts=held_positive,decision="insufficient positive fit or holdout support")
    if positive>=30 and held_positive>=8:
        simple,full=fit(x[:,:3],y,w),fit(x,y,w)
        out["model"]=dict(baseline=simple,closure=full)
        for name,groups in (("ordinary_hold",hg),("strict_diagnostic",sg)):
            xh,yh,wh,ch,bh=arrays(groups)
            s,f=predict(xh[:,:3],simple),predict(xh,full)
            p0,p1=metrics(yh,s,wh,ch),metrics(yh,f,wh,ch)
            d=(yh-s)**2-(yh-f)**2
            by_board=[float(np.average(d[bh==b],weights=wh[bh==b])) for b in sorted(set(bh))]
            rng=np.random.default_rng(288)
            boot=rng.choice(by_board,(6000,len(by_board)),replace=True).mean(axis=1)
            out[name]=dict(baseline=p0,closure=p1,board_mean_brier_gain=float(np.mean(by_board)),
                           board_bootstrap_brier_gain_95=np.quantile(boot,[.025,.975]).tolist())
        # Descriptive diagnostic only: do the held gains persist for proposed
        # terms, as distinct from premiums the incumbent already chose?
        out["descriptive_subgroups"]={}
        for natural,group in ((False,"new_terms"),(True,"natural_terms")):
            for price in (2,3):
                selected=[]
                for g in hg:
                    cs=[[q for q in c if q["natural"]==natural and q["x"][0]==price] for c in g["contexts"]]
                    selected.append(dict(g,contexts=[c for c in cs if c]))
                xs,ys,ws,cs,_=arrays(selected)
                if len(ys):
                    out["descriptive_subgroups"][f"{group}/{price}"]=dict(
                        positions=len(set(cs)),quotes=len(ys),exact=int(ys.sum()),
                        baseline=metrics(ys,predict(xs[:,:3],simple),ws,cs),
                        learned=metrics(ys,predict(xs,full),ws,cs))
        h=out["ordinary_hold"]
        improved=(h["closure"]["brier"]<=.98*h["baseline"]["brier"] and
                  h["closure"]["average_precision"]>h["baseline"]["average_precision"] and
                  h["board_bootstrap_brier_gain_95"][0]>0)
        out["decision"]="eligible for separate terminal experiments only" if improved else "no reliable held-out improvement"
    save(a.output,out)
    print(json.dumps({k:v for k,v in out.items() if k!="model"},indent=2))


if __name__=="__main__":
    main()
