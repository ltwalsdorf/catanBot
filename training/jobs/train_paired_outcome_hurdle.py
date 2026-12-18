"""Separate win discordance from its direction on matched futures."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

import train_card_tape_budget as design
from train_expert_disagreement import RIDGE, predict
from train_planning_v2 import save

t=design.t
TAPES={"fit":6,"hold":8}
MIN_SIGN=6


def signed(q):
    return [b[0]-a[0] for a,b in q["outcomes"]]


def support(rows):
    return {str(s):{str(k):sum(y==k for r in rows if r["strict"]==s for y in signed(r["position"]))
                    for k in (-1,0,1)} for s in (False,True)}


def sufficient(g):
    return all(min(v["-1"],v["1"])>=MIN_SIGN for v in g.values())


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-40.,40.)))


def logistic(x,y,denom):
    reg=np.asarray([RIDGE/4]+[RIDGE]*(x.shape[1]-1))
    w=np.zeros(x.shape[1])
    def value(a):
        f=x@a
        return float(np.sum(np.logaddexp(0,f)-y*f)/denom+.5*np.sum(reg*a*a))
    for _ in range(40):
        p=sigmoid(x@w)
        g=x.T@(p-y)/denom+reg*w
        h=x.T@((p*(1-p))[:,None]*x)/denom+np.diag(reg)
        delta=np.linalg.solve(h,g)
        if np.max(np.abs(delta))<1e-11:
            break
        f0=value(w)
        s=1.
        while s>1e-8 and value(w-s*delta)>f0:
            s*=.5
        w-=s*delta
    return w.tolist()


def fit(rows):
    ridge=t.fit(rows)["base"]
    pos=[r["position"] for r in rows]
    x=np.asarray([r["x"] for r in pos])
    z=np.column_stack((np.ones(len(x)),(x-ridge["center"])/ridge["scale"]))
    n=[len(q["outcomes"]) for q in pos]
    if set(n)!={TAPES["fit"]}:
        raise ValueError("Fit menus must carry equal tape weights")
    a=np.repeat(z,n,axis=0)
    y=np.asarray([v for q in pos for v in signed(q)])
    nonzero=y!=0
    return dict(ridge=ridge,changes=logistic(a,nonzero,len(y)),
                direction=logistic(a[nonzero],y[nonzero]>0,len(y)),
                constant_change=float(nonzero.mean()))


def probabilities(model,x):
    base=model["ridge"]
    z=np.r_[1.,(np.asarray(x)-base["center"])/base["scale"]]
    c=float(sigmoid(z@model["changes"]))
    p=float(sigmoid(z@model["direction"]))
    return (c*(1-p),1-c,c*p)


def metrics(rows,model):
    result={}
    for strict in (False,True):
        wins,edits=Counter(),Counter()
        errors=Counter()
        halves=[Counter(),Counter()]
        n,menus=0,0
        for row in rows:
            if row["strict"]!=strict:
                continue
            q=row["position"]
            menus+=1
            p=probabilities(model,q["x"])
            pchange=p[0]+p[2]
            y=signed(q)
            estimates=dict(ridge=predict(model["ridge"],q["x"]),hurdle=p[2]-p[0])
            choose={k:int(v>=t.MARGIN) for k,v in estimates.items()}
            edits.update(choose)
            edits["disagree"]+=choose["ridge"]!=choose["hurdle"]
            errors.update({k:(v-float(np.mean(y)))**2 for k,v in estimates.items()})
            for i,(pair,s) in enumerate(zip(q["outcomes"],y,strict=True)):
                n+=1
                errors["change_brier"]+=(pchange-int(s!=0))**2
                errors["base_change_brier"]+=(model["constant_change"]-int(s!=0))**2
                errors["class_log_loss"]-=float(np.log(max(1e-15,p[s+1])))
                for k,j in (dict(anchor=0,always=1)|choose).items():
                    w=pair[j][0]
                    wins[k]+=w
                    halves[i//4][k]+=w
        result["strict" if strict else "ordinary"]=dict(
            n=n,menus=menus,wins=wins,edits=edits,halves=halves,
            errors={k:float(v/(menus if k in ("ridge","hurdle") else n)) for k,v in errors.items()})
    return result


def passes(r):
    return all(g["edits"]["hurdle"]>=5 and g["edits"]["disagree"]>=4
               and g["wins"]["hurdle"]>max(g["wins"][k] for k in ("ridge","anchor"))
               and all(h["hurdle"]>=h["anchor"] for h in g["halves"]) for g in r.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=38047000)
    p.add_argument("--boards",type=int,default=84)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<1000 or a.boards%6:
        p.error("Require complete order blocks")
    docs=Path("docs")
    cat={j["id"]:j for j in json.loads((docs/"bots.json").read_bytes())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (t.p.prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=t.p.prior.PIN:
        raise ValueError("Wrong incumbent")
    meta=dict(seed=a.seed,boards=a.boards,champion_sha256=t.p.prior.PIN,
              graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
              design_source_sha256=sha256(Path(design.__file__).read_bytes()).hexdigest(),
              mature_source_sha256=sha256(Path(t.__file__).read_bytes()).hexdigest(),
              base=check_output(["git","rev-parse","HEAD"],text=True).strip(),tapes=TAPES)
    def raw(k,data):
        return t.p.core.write_raw(a.output.with_suffix("."+k+".json.gz"),data)
    with ProcessPoolExecutor(a.workers,initializer=t.p.prior.init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        census={}
        for f,off in (("fit",0),("hold",2000)):
            census[f]=list(pool.map(t.census,((a.seed+i+off,i%6,s,b) for i in range(a.boards)
                                               for s in range(4) for b in (False,True))))
            print("census",f,len(census[f]),flush=True)
        plan=design.schedule(census)
        r=dict(meta=meta,census_sha256=raw("census",census),plan_sha256=raw("plan",plan),diagnostic_pass=False)
        print("plan frozen",{k:len(v) for k,v in plan.items()},flush=True)
        if plan:
            def collect(k):
                rows=[]
                for i,q in enumerate(pool.map(t.label,((row,TAPES[k]) for row in plan[k])),1):
                    rows.append(q)
                    if i%8==0:
                        print(k,i,flush=True)
                return rows
            fresh=collect("fit")
            g=support(fresh)
            r.update(fit_sha256=raw("fit",fresh),fit_sign_support=g)
            print("sign coverage",g,flush=True)
            if sufficient(g):
                heads=fit(fresh)
                m=a.output.with_suffix(".model.json")
                save(m,heads)
                r["model_sha256"]=sha256(m.read_bytes()).hexdigest()
                print("model frozen",r["model_sha256"],flush=True)
                held=collect("hold")
                stats=metrics(held,heads)
                r.update(hold_sha256=raw("hold",held),hold=stats,diagnostic_pass=passes(stats))
    save(a.output,r)
    print("done",r["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
