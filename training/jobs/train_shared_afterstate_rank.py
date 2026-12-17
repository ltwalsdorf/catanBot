"""Train a shared anchor-relative ranking model on the frozen Ch318 menus."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from audit_coverage_first_rank import read
from audit_public_afterstate_menus import audit as audit_menu
from collect_public_afterstate_menus import FEATURES,KINDS,replay,stable
from collect_search_teacher import init
from simulator import Action
from train_coverage_first_rank import write_raw
from train_expert_disagreement import branch
from train_planning_v2 import save

MANIFEST="3b0e40c9d658fe26cc6413f76688cf11774f6f3fa862587876918805a7bd5a00"
CENSUS="8beaefcd6926b4be3721b952404ac95c5d164c3cccde665684673c5966d5b38f"
BUDGET={"fit":8,"hold":6}
TAPES=4
MARGIN=.035
RIDGE=.35
BASE=tuple("action_"+k for k in KINDS)+("incumbent_score_gap",)
EXTRA=tuple(x for x in FEATURES if x.startswith(("delta_","newly_funded_")))
INTERACTIONS=(("source_score","delta_score"),("source_score","delta_production"),
    ("source_score","delta_funded_buy"),("source_cards","delta_cards"),
    ("source_production","delta_production"),("source_settlement_sites","delta_settlement_sites"),
    ("source_port_discount","delta_gap_road"),("highest_rival_points","delta_score"))


def load_manifest(p):
    m=json.loads(p.read_text())
    if m["census_sha256"]!=CENSUS or m["menu_sha256"]!=MANIFEST:
        raise ValueError("Frozen input does not match Ch318")
    c=read(p.with_suffix(".census.json.gz"),CENSUS,True)
    q=read(p.with_suffix(".menus.json.gz"),MANIFEST,True)
    audit_menu(m,c,q)
    return m,q


def select(menus):
    jobs={}
    for f,cap in BUDGET.items():
        slots=Counter()
        jobs[f]=[]
        for r in menus[f]:
            k=(r["strict"],r["slot"])
            if slots[k]>=cap:
                continue
            slots[k]+=1
            jobs[f].append(r)
        if len(slots)!=16 or any(n!=cap for n in slots.values()):
            raise ValueError("Fixed strata budget not met")
    return jobs


def label(row):
    sim,p=replay(row)
    if p!=row["position"]:
        raise ValueError("Frozen feature vector did not replay")
    moves=[Action(a,tuple(args)) for a,args in [v["move"] for v in p["actions"]]]
    for a in moves:
        sim.game.validate(a)
    memo={id(m):m for bot in sim.bots if (m:=getattr(getattr(bot,"bot",bot),"model",None)) is not None}
    keys=row["tapes"][:TAPES]
    return {"menu_sha256":row["menu_sha256"],"seed":row["seed"],"seat":row["seat"],
            "strict":row["strict"],"tapes":keys,
            "outcomes":[[branch(sim,memo,a,k,row["seat"]) for a in moves] for k in keys]}


def vector(action,anchor,context):
    a=dict(zip(FEATURES,action["x"],strict=True))
    b=dict(zip(FEATURES,anchor["x"],strict=True))
    d=lambda k:a[k]-b[k]
    x=[d(k) for k in BASE]
    if context:
        x.extend(d(k) for k in EXTRA)
        x.extend(a[k]*d(j) for k,j in INTERACTIONS)
    return x


def groups(menus,labels,context):
    for r,z in zip(menus,labels,strict=True):
        a,*alts=r["position"]["actions"]
        y=np.asarray(z["outcomes"],dtype=int)
        dx=[vector(b,a,context) for b in alts]
        dy=(y[:,1:,0]-y[:,0:1,0]).mean(axis=0)
        yield dx,dy


def fit(menus,labels,context):
    x,y,w=[],[],[]
    for dx,dy in groups(menus,labels,context):
        x.extend(dx)
        y.extend(dy)
        w.extend([1/len(dy)]*len(dy))
    x,y,w=(np.asarray(a,dtype=float) for a in (x,y,w))
    scale=np.maximum(.08,np.sqrt(np.average(x*x,axis=0,weights=w)))
    z=x/scale
    gram=(z*w[:,None]).T@z/w.sum()
    moment=z.T@(w*y)/w.sum()
    weights=np.linalg.solve(gram+RIDGE*np.eye(z.shape[1]),moment)
    features=list(BASE)+([*EXTRA,*(f"{a}*{b}" for a,b in INTERACTIONS)] if context else [])
    return {"context":context,"features":features,"scale":scale.tolist(),"weights":weights.tolist(),
            "ridge":RIDGE,"margin":MARGIN,"samples":len(menus),"contrasts":len(y)}


def choose(menu,model):
    a,*alts=menu["position"]["actions"]
    x=np.array([vector(b,a,model["context"]) for b in alts])
    scores=(x/np.asarray(model["scale"]))@np.asarray(model["weights"])
    k=int(np.argmax(scores))
    return k+1 if scores[k]>=model["margin"] else 0


def metrics(menus,labels,models,seed):
    names=list(models)
    report={}
    prng=np.random.default_rng(seed)
    for strict in (False,True):
        tag="strict" if strict else "ordinary"
        halves=[{"n":0,"incumbent":0,**{k:0 for k in names}} for _ in range(2)]
        bands={b:{"n":0,"incumbent":0,**{k:0 for k in names}} for b in ("3-4","5-7")}
        edits=Counter({k:0 for k in names})
        action_counts={k:Counter() for k in names}
        board_totals={}
        for r,z in zip(menus,labels,strict=True):
            if r["strict"]!=strict:
                continue
            y=np.asarray(z["outcomes"],dtype=int)[:,:,0]
            selected={k:choose(r,m) for k,m in models.items()}
            votes={"incumbent":0,**selected}
            band=bands[r["position"]["band"]]
            band["n"]+=TAPES
            b=board_totals.setdefault(r["seed"],np.zeros(len(names)+1,dtype=int))
            b[-1]+=TAPES
            for i,(k,j) in enumerate(selected.items()):
                b[i]+=int(y[:,j].sum()-y[:,0].sum())
                if j:
                    edits[k]+=1
                    t=r["position"]["actions"]
                    action_counts[k][t[0]["move"][0]+">"+t[j]["move"][0]]+=1
            for k,j in votes.items():
                band[k]+=int(y[:,j].sum())
            for j,h in enumerate(halves):
                h["n"]+=TAPES//2
                for k,v in votes.items():
                    h[k]+=int(y[j*2:(j+1)*2,v].sum())
        b=np.stack(list(board_totals.values()))
        draws=b[prng.integers(len(b),size=(4096,len(b)))].sum(axis=1)
        limits=np.quantile(draws[:,:-1]/draws[:,-1:],[.025,.975],axis=0).T
        report[tag]={"halves":halves,"bands":bands,"edits":dict(edits),
                     "changes":{k:dict(v) for k,v in action_counts.items()},
                     "board_count":len(b),"board_bootstrap_95":dict(zip(names,limits.tolist(),strict=True))}
    return report


def ready(result):
    return all(group["edits"]["context"]>=8 and
        all(h["context"]>h["incumbent"] and h["context"]>=h["control"] for h in group["halves"])
        and group["board_bootstrap_95"]["context"][0]>0 for group in result.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path("experiments/challengers/318/census.json"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    m,menus=load_manifest(a.source)
    jobs=select(menus)
    paths={k:a.output.with_suffix(f".{k}.json.gz") for k in jobs}
    model_path=a.output.with_suffix(".model.json")
    manifest={k:[(r["menu_sha256"],r["tapes"][:TAPES]) for r in rows] for k,rows in jobs.items()}
    meta=dict(source_manifest_sha256=MANIFEST,source_census_sha256=CENSUS,budget=BUDGET,
        tapes=TAPES,schedule_sha256=stable(manifest),seed=m["meta"]["seed"],base=check_output(
            ["git","rev-parse","HEAD"],text=True).strip(),source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    pin=m["meta"]
    champion=(docs/cat[pin["champion"]]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    for expected,b in ((pin["champion_sha256"],champion),(pin["graph_sha256"],graph),
                       (pin["simulator_sha256"],Path("simulator.py").read_bytes())):
        if sha256(b).hexdigest()!=expected:
            raise ValueError("Pinned engine or policy differed")
    save(a.output.with_suffix(".plan.json"),dict(meta=meta,config={"ridge":RIDGE,"margin":MARGIN},
        positions={k:len(v) for k,v in jobs.items()},branches={
            k:sum(len(r["position"]["actions"])*TAPES for r in rows) for k,rows in jobs.items()}))
    labels={}
    digests={}
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champion),graph)) as pool:
        for f in ("fit","hold"):
            labels[f]=[]
            for i,z in enumerate(pool.map(label,jobs[f]),1):
                labels[f].append(z)
                if i%8==0:
                    print(f,i,"of",len(jobs[f]),flush=True)
            digests[f]=write_raw(paths[f],labels[f])
            if f=="fit":
                models={k:fit(jobs[f],labels[f],context) for k,context in (("control",False),("context",True))}
                save(model_path,models)
                print("fit frozen; opening holdout",flush=True)
    results={k:metrics(jobs[k],labels[k],models,33847319+i) for i,k in enumerate(jobs)}
    save(a.output,dict(meta=meta,labels=digests,model_sha256=sha256(model_path.read_bytes()).hexdigest(),
                       results=results,diagnostic_pass=ready(results["hold"])))
    print("done",ready(results["hold"]),flush=True)


if __name__=="__main__":
    main()
