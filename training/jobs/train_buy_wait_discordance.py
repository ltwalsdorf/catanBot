"""Separate probability of changing the outcome from the direction of that change."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
import gzip
import json

import numpy as np

import train_buy_wait_race_value as lab
from train_planning_v2 import save

SEED=50947000
BOARDS=72
QUOTA={"fit":14,"hold":12}
DONOR=Path("experiments/challengers/469/paired.fit-labels.json.gz")
RIDGE=.10
MARGIN=.025


def jobs(fold):
    return [(SEED+2000*(fold=="hold")+i,i%6,p,s) for i in range(BOARDS)
            for p in range(4) for s in (False,True)]


def select(rows,fold):
    take=lab.select(rows)
    return [r for s in (False,True) for r in [z for z in take if z["strict"]==s][:QUOTA[fold]]]


def raw(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def donors():
    manifest=json.loads(DONOR.with_name("paired.json").read_bytes())
    assert digest(DONOR)==manifest["files"]["fit_labels"]
    assert digest(Path(lab.__file__))==manifest["job"]
    rows=raw(DONOR)
    assert all(manifest["seed"]<=z["row"]["seed"]<manifest["seed"]+60 for z in rows)
    return rows


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-20,20)))


def logistic(u,success,trials,w):
    """Regularized binomial fit, per-board weighting supplied by caller."""
    b=np.zeros(u.shape[1])
    pen=np.eye(u.shape[1])*RIDGE
    pen[0,0]/=10
    for _ in range(15):
        p=sigmoid(u@b)
        h=(u.T*(w*trials*p*(1-p)))@u+pen
        grad=u.T@(w*(success-trials*p))-pen@b
        b+=np.linalg.solve(h,grad)
    return b


def fit(rows):
    x=np.asarray([z["row"]["position"]["x"] for z in rows])
    scale=np.maximum(.15,np.sqrt(np.mean(x*x,axis=0)))
    u=x/scale
    positive,negative,n=np.asarray([
        [sum(b[0]>a[0] for a,b in z["outcomes"]),
         sum(b[0]<a[0] for a,b in z["outcomes"]),len(z["outcomes"])]
        for z in rows],float).T
    w=np.full(len(rows),1/len(rows))/n
    # The same features, same rows and same tapes feed both baselines and the factorization.
    y=(positive-negative)/n
    direct=np.linalg.solve(u.T@u/len(u)+RIDGE*np.eye(u.shape[1]),u.T@y/len(u))
    change=logistic(u,positive+negative,n,w)
    direction=logistic(u,positive,positive+negative,w)
    return dict(scale=scale.tolist(),direct=direct.tolist(),change=change.tolist(),
                direction=direction.tolist())


def predictions(rows,m):
    q=np.asarray([r["row"]["position"]["x"] for r in rows])/m["scale"]
    d=q@m["direct"]
    chance=sigmoid(q@m["change"])
    sign=2*sigmoid(q@m["direction"])-1
    return d,chance,sign


def stats(rows,m):
    out={}
    for s in (False,True):
        rs=[r for r in rows if r["row"]["strict"]==s]
        d,c,p=predictions(rs,m)
        f=c*p
        use=dict(natural=set(),alternate=set(range(len(rs))),direct=set(np.flatnonzero(d>=MARGIN)),
                 factor=set(np.flatnonzero(f>=MARGIN)),sign=set(np.flatnonzero(p>=MARGIN)))
        use["direct_matched"]=set(np.argsort(-d,kind="stable")[:len(use["factor"])])
        use["sign_matched"]=set(np.argsort(-p,kind="stable")[:len(use["factor"])])
        outcomes=[b[0]-a[0] for r in rs for a,b in r["outcomes"]]
        out[str(int(s))]=dict(menus=len(rs),tapes=len(outcomes),discordant=sum(v!=0 for v in outcomes),
            wins={k:sum(z[int(i in mask)][0] for i,r in enumerate(rs) for z in r["outcomes"]) for k,mask in use.items()},
            edits={k:len(v) for k,v in use.items()},
            different={k:len(use["factor"]^use[k]) for k in ("direct_matched","sign_matched")},
            change_brier=float(np.mean([(prob-int(a[0]!=b[0]))**2 for prob,r in zip(c,rs,strict=True)
                                        for a,b in r["outcomes"]])))
    return out


def gate(z):
    return all(min(r["different"].values())>=2 and
               r["wins"]["factor"]>=max(v for k,v in r["wins"].items() if k!="factor")+2
               for r in z.values())


def metadata():
    init,pins=lab.framework.setup()
    return init,{**pins,"source":digest(Path(__file__)),"features":digest(Path(lab.__file__)),
                 "donor":digest(DONOR)}


def run(p,workers):
    init,pins=metadata()
    fit_donor=donors()
    out=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,boards=BOARDS,
             quota=QUOTA,pins=pins,donor_rows=len(fit_donor),files={},gate=False)
    with ProcessPoolExecutor(workers,initializer=lab.core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            c=list(pool.map(lab.census,jobs(fold),chunksize=2))
            out["files"][fold+"_census"]=lab.core.write_raw(p.with_suffix(f".{fold}-census.json.gz"),c)
            plan=select(c,fold)
            print(fold,"selected",len(plan),flush=True)
            if len(plan)!=2*QUOTA[fold]:
                out["decision"]=f"{fold}: insufficient coverage"
                break
            z=list(pool.map(lab.label,plan,chunksize=1))
            out["files"][fold+"_labels"]=lab.core.write_raw(p.with_suffix(f".{fold}-labels.json.gz"),z)
            if fold=="fit":
                m=fit(fit_donor+z)
                path=p.with_suffix(".model.json")
                save(path,m)
                out["files"]["model"]=digest(path)
            out[fold]=stats(z,m)
            print(fold,out[fold],flush=True)
            if fold=="hold":
                out["gate"]=gate(out[fold])
                out["decision"]="Queue fresh full games" if out["gate"] else "No advancement"
            save(p,out)
    save(p,out)


def audit(p):
    init,pins=metadata()
    lab.core.core.init(*init)
    d=json.loads(p.read_bytes())
    assert pins==d["pins"]
    inputs={}
    for k,h in d["files"].items():
        f=p.with_suffix(".model.json" if k=="model" else "."+k.replace("_","-")+".json.gz")
        assert digest(f)==h
        inputs[k]=f
    donor=donors()
    assert len(donor)==d["donor_rows"]
    boards={z["row"]["seed"] for z in donor}
    ts={t for z in donor for t in z["tapes"]}
    branches=replays=0
    for fold in ("fit","hold"):
        key=fold+"_census"
        if key not in inputs:
            assert fold=="hold" and not d["gate"]
            break
        c=raw(inputs[key])
        kk=[tuple(z[k] for k in lab.KEYS) for z in c]
        assert kk==jobs(fold) and not boards&{k[0] for k in kk}
        boards.update(k[0] for k in kk)
        sel=select(c,fold)
        if len(sel)!=2*QUOTA[fold]:
            assert fold+"_labels" not in inputs and not d["gate"]
            break
        labels=raw(inputs[fold+"_labels"])
        assert [z["row"] for z in labels]==sel
        for z in labels:
            assert len(z["tapes"])==lab.TAPES==len(z["outcomes"]) and not ts.intersection(z["tapes"])
            ts.update(z["tapes"])
            assert all(len(pair)==2 and all(b[0] in (0,1) and b[1]>=z["row"]["position"]["turn"]
                                           for b in pair) for pair in z["outcomes"])
            branches+=2*len(z["tapes"])
        for j in (0,1,QUOTA[fold],QUOTA[fold]+1):
            assert lab.label(sel[j])==labels[j]
            replays+=1
        if fold=="fit":
            m=json.loads(inputs["model"].read_bytes())
            assert fit(donor+labels)==m
        assert stats(labels,m)==d[fold]
        if fold=="hold":
            assert gate(d[fold])==d["gate"]
    r=dict(passed=True,branches=branches,exact_replays=replays,report_sha256=digest(p))
    save(p.with_suffix(".audit.json"),r)
    print(r)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    ap.add_argument("--audit",action="store_true")
    a=ap.parse_args()
    if a.audit:
        audit(a.output)
    else:
        run(a.output,a.workers)
