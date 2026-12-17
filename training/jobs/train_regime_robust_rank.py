"""Freeze a two-head worst-regime ranker on Ch319 fit and test on new boards."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

import collect_public_afterstate_menus as m
import train_shared_afterstate_rank as t
from audit_coverage_first_rank import read
from collect_search_teacher import init
from fit_dense_value import CONTROL,PIN
from train_planning_v2 import save
from train_coverage_first_rank import write_raw

FIT_SHA="35c6eda66ede3829fa22d3ff7bf4e0a7c5d5b3902e03f69671b78931f17b2f2d"
PENALTY=1.4
CAP=4
NAMES=("incumbent","pooled","joint_mean","worst_regime")


def train():
    _,data=t.load_manifest(Path("experiments/challengers/318/census.json"))
    jobs=t.select(data)["fit"]
    z=read(Path("experiments/challengers/319/paired.fit.json.gz"),FIT_SHA,True)
    for r,y in zip(jobs,z,strict=True):
        if any(r[k]!=y[k] for k in ("menu_sha256","seed","seat","strict")) or r["tapes"][:t.TAPES]!=y["tapes"]:
            raise ValueError("Fitting labels outside frozen manifest")
    pooled=t.fit(jobs,z,True)
    scale=np.asarray(pooled["scale"])
    x=[]; y=[]; w=[]
    for r,(dx,dy) in zip(jobs,t.groups(jobs,z,True),strict=True):
        q=np.asarray(dx)/scale
        x.extend(np.c_[q,q*(1 if r["strict"] else -1)])
        y.extend(dy)
        w.extend([1/len(dy)]*len(dy))
    x,y,w=map(np.asarray,(x,y,w))
    penalty=np.diag(np.r_[[t.RIDGE]*len(scale),[PENALTY]*len(scale)])
    b=np.linalg.solve((x*w[:,None]).T@x/w.sum()+penalty,x.T@(w*y)/w.sum())
    return dict(pooled=pooled,shared=b[:len(scale)].tolist(),residual=b[len(scale):].tolist(),
                penalty=PENALTY,fit_sha256=FIT_SHA)


def choices(menu,model):
    a,*bs=menu["position"]["actions"]
    x=np.asarray([t.vector(b,a,True) for b in bs])/model["pooled"]["scale"]
    mean=x@model["shared"]
    width=abs(x@model["residual"])
    def pick(scores):
        j=int(np.argmax(scores))
        return j+1 if scores[j]>=t.MARGIN else 0
    return (0,t.choose(menu,model["pooled"]),pick(mean),pick(mean-width))


def plan(census):
    counts,q=m.schedule({"hold":census})
    cell=Counter()
    selected=[]
    for r in q["hold"]:
        k=(r["strict"],r["slot"])
        if cell[k]<CAP:
            selected.append(r)
            cell[k]+=1
    if len(cell)!=16 or min(cell.values())!=CAP:
        raise ValueError("Incomplete fresh benchmark strata")
    return counts,selected


def evaluate(rows,model):
    report={}
    rng=np.random.default_rng(34047321)
    for strict in (False,True):
        half=np.zeros((2,4),int)
        edits=np.zeros(4,int)
        byboard={}
        for r,z in rows:
            if r["strict"]!=strict:
                continue
            pick=choices(r,model)
            y=np.asarray(z["outcomes"],int)[:,:,0][:,pick]
            half[0]+=y[:2].sum(axis=0)
            half[1]+=y[2:].sum(axis=0)
            edits+=np.asarray(pick)>0
            b=byboard.setdefault(r["seed"],np.zeros(4,int))
            b[:3]+=(y[:,1:]-y[:,0,None]).sum(axis=0)
            b[3]+=len(y)
        v=np.asarray(list(byboard.values()))
        d=v[rng.integers(len(v),size=(4096,len(v)))].sum(axis=1)
        report["strict" if strict else "ordinary"]={
            "n":int(v[:,3].sum()),"board_count":len(v),
            "halves":[dict(zip(NAMES,q)) for q in half.tolist()],
            "wins":dict(zip(NAMES,half.sum(axis=0).tolist())),
            "edits":dict(zip(NAMES,edits.tolist())),
            "board_bootstrap_95":dict(zip(NAMES[1:],np.quantile(d[:,:3]/d[:,3:],[.025,.975],axis=0).T.tolist()))}
    return report


def ready(result):
    return all(v["edits"]["worst_regime"]>=6 and v["board_bootstrap_95"]["worst_regime"][0]>0
               and all(h["worst_regime"]>h["incumbent"] and h["worst_regime"]>=max(h["pooled"],h["joint_mean"])
                       for h in v["halves"]) for v in result.values())


def label(r):
    row=m.expand(r)
    return [row,t.label(row)]


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seed",type=int,default=34047000)
    p.add_argument("--boards",type=int,default=24)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<1000 or a.boards%6:
        p.error("Use complete six-order blocks")
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champ=(docs/cat[CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:
        raise ValueError("Wrong incumbent")
    model=train()
    mp=a.output.with_suffix(".model.json")
    save(mp,model)
    meta={"seed":a.seed,"boards":a.boards,"tapes":t.TAPES,"cap":CAP,"fit_sha256":FIT_SHA,
          "champion_sha256":PIN,"graph_sha256":sha256(graph).hexdigest(),
          "simulator_sha256":sha256(Path("simulator.py").read_bytes()).hexdigest(),
          "source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
          "base":check_output(["git","rev-parse","HEAD"],text=True).strip()}
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        jobs=[(a.seed+i,i%6,s,b) for i in range(a.boards) for b in (False,True) for s in range(4)]
        census=list(pool.map(m.census_job,jobs))
        counts,selected=plan(census)
        print("fresh balanced census",len(census),"selected",len(selected),flush=True)
        cd=write_raw(a.output.with_suffix(".census.json.gz"),census)
        rows=[]
        for i,z in enumerate(pool.map(label,selected),1):
            rows.append(z)
            if i%8==0: print("label",i,"of",len(selected),flush=True)
    r=evaluate(rows,model)
    save(a.output,dict(meta=meta,counts=counts,metrics=r,diagnostic_pass=ready(r),census_sha256=cd,
        model_sha256=sha256(mp.read_bytes()).hexdigest(),
        rollout_sha256=write_raw(a.output.with_suffix(".rollouts.json.gz"),rows)))
    print("done",ready(r),flush=True)


if __name__=="__main__":
    main()
