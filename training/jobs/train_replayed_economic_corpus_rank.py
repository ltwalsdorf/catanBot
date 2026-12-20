"""Reconstruct public economic features from pinned, fit-only archives."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from simulator import Action
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_coverage_first_rank as core
import train_graph_proposal_strata as setup_ref
import train_graph_opening_state_mix_rank as donkey
import train_future_scoring_flex_rank as base
import train_menu_relative_rank as design

SEED=48147000
BOARDS=60
TAPES=design.TAPES
KEYS=design.KEYS
KINDS=design.KINDS
MARGIN=.045
HEADS=("local","pooled","balanced")
ARMS=("natural","alternative","local","pooled","local_matched","pooled_matched","balanced")
PINS={
455:("4891e8ebf1071626d17be99645a5fd1e8ec3fe6b0f57ba5391e1f83ca83ff242","e2986c3b90cd1780d058be3c6958576d9cc3cb01b6d4016bc365393807ff9a4c"),
456:("b696f73a469c0ec4825899f9aa89839bce0de14a74597525fe8f606bbff0397d","61f1d21c979d4aea9fb77028f1878dcb49a9593a9e0fa2f683d4926504b9cfc6"),
458:("dd49bd4a5ff1e11ff661a99ad88d84a10e33b4fd7a0fd7fe81edc1d08975623f","61bf2f6b3ab3699bb16e8f4e2a930b5902e3998c8c3dd7ebfcf8f147b54919f3"),
459:("8610d3688a82bdf1d0f56c96da4cbcae2ccc16800485838b73215da33fcf0289","ef6f1afac6de3913a80c3fea6409f64daf19f1dc4d82a53ccf4ef78145bbdd9e"),
460:("104f31604321d0cc2e78d0200f2b9f54ad898401d93a6b64a99f3620787e2d8f","b9b27c4fe9ddb0ef9f5c16b1836d19f7cf0884f28406c987ed6d38e38ece380d"),
}


def archive_jobs(pins):
    jobs=[]
    forbidden=set(range(SEED,SEED+BOARDS))|set(range(SEED+2000,SEED+2000+BOARDS))
    seen=set()
    for n,(mh,dh) in PINS.items():
        p=Path(f"experiments/challengers/{n}/paired")
        a=p.with_suffix(".json").read_bytes()
        b=p.with_suffix(".fit-labels.json.gz").read_bytes()
        meta=json.loads(a)
        if sha256(a).hexdigest()!=mh or sha256(b).hexdigest()!=dh or meta["files"]["fit_labels"]!=dh:
            raise ValueError("Archived fit file changed")
        if any(meta["pins"][k]!=pins[k] for k in ("simulator","graph","champion")):
            raise ValueError("Historical and current engines or rivals differ")
        fit=set(range(meta["seed"],meta["seed"]+meta["boards"]))
        if fit & (forbidden|seen):
            raise ValueError("Board bands overlap")
        seen|=fit
        for r in json.loads(decompress(b)):
            if r["seed"] not in fit:
                raise ValueError("An archive contains a non-fitting board")
            p=r["position"]
            want=donkey.tapes(r,len(p["tapes"])) if n==459 else design.tapes(r,len(p["tapes"]))
            if p["tapes"]!=want:
                raise ValueError("Cannot identify exact historical tapes")
            jobs.append((n,r))
    return jobs


def exact(r,n=0):
    p=r["position"]
    moves=[Action(k,tuple(a)) for k,a in p["actions"]]
    if n==459:
        r0={**r,"position":{k:v for k,v in p.items() if k not in ("tapes","rollouts")}}
        sim=donkey.run_source(tuple(r[k] for k in donkey.KEYS),r0)
        b,v=sim.decision()
    else:
        sim=core.source(*(r[k] for k in KEYS))
        for i in range(p["step"]+1):
            b,v=sim.decision()
            guard=locked(b)
            a=b.choose(v)
            if i<p["step"]:
                sim.advance(a)
        if a!=moves[0] or guard or locked(b):
            raise ValueError("Historical literal incumbent or win protection disagrees")
    if (v.seat!=r["seat"] or v.turn!=p["turn"] or v.phase!="main" or v.offer is not None
        or any(m not in v.actions or m.kind not in KINDS for m in moves)
        or len({m.kind for m in moves})!=len(moves) or max(v.scores)>=9
        or any(m.kind in ("city","settlement") for m in v.actions)):
        raise ValueError("Expected legal economic action from the exact source state")
    root=core.initial(v)
    signatures=[core.signature(v,m,root) for m in moves]
    x0=signatures[0]
    if x0[0]>=10 or any(x[0]!=x0[0] for x in signatures):
        raise ValueError("Archived move can change protected point value")
    j=v.seat
    h=[(v.scores[j]-5.5)/3,(v.scores[j]-max(x for k,x in enumerate(v.scores) if j!=k))/4,v.turn/100]
    scored=[b.score(v,a) for a in moves]
    if max(scored)>=100:
        raise ValueError("A scoring certificate bypassed selection")
    x=[]
    for i,m in enumerate(moves[1:],1):
        u=[*(b-a for a,b in zip(x0[1:],signatures[i][1:],strict=True)),
             *(int(m.kind==k)-int(moves[0].kind==k) for k in KINDS),(scored[i]-scored[0])/10]
        x.append([1,*h,*u,*(z*t for z in h for t in u)])
    return sim,moves,x


def hrow(task):
    n,r=task
    _,_,x=exact(r,n)
    p=r["position"]
    # Retain only terminal outcomes; auxiliary labels are deliberately excluded.
    return {**{k:r[k] for k in KEYS},"study":n,"donor":bool(r.get("donor")),
            "position":{**{k:p[k] for k in ("actions","step","turn","tapes","stage")}, "x":x,
                        "rollouts":[[g[:2] for g in z] for z in p["rollouts"]]}}


def jobs(fold):
    return [(SEED+2000*(fold=="hold")+i,i%6,p,s) for i in range(BOARDS)
            for p in range(4) for s in (False,True)]


def label(task):
    r,n=task
    p=r["position"]
    sim,moves,x=exact(r)
    if len(x)!=1 or x[0]!=p["x"]:
        raise ValueError("New and common feature encoders diverged")
    ts=design.tapes(r,n)
    return {**r,"study":0,"position":{**p,"x":x,"tapes":ts,
            "rollouts":[[branch(sim,a,t,r["seat"]) for a in moves] for t in ts]}}


def fit(local,history):
    out={}
    for name in HEADS:
        sample=local if name=="local" else local+history
        counts=Counter(r["study"] for r in sample)
        x,y,w=[],[],[]
        for r in sample:
            p=r["position"]
            per_menu=1 if name!="balanced" else (.5/counts[0] if r["study"]==0 else
                        .5/(len(PINS)*counts[r["study"]]))
            for j,row in enumerate(p["x"],1):
                x.append(row)
                y.append(np.mean([z[j][0]-z[0][0] for z in p["rollouts"]]))
                w.append(per_menu/len(p["x"]))
        x,y,w=map(np.asarray,(x,y,w))
        w=w/w.sum()
        scale=np.maximum(.15,np.sqrt(np.sum(w[:,None]*np.square(x),axis=0)))
        u=x/scale
        beta=np.linalg.solve(u.T@(w[:,None]*u)+.65*np.eye(u.shape[1]),u.T@(w*y))
        out[name]=dict(scale=scale.tolist(),w=beta.tolist(),menus=len(sample),contrasts=len(x),
                       local_weight=float(sum(t for t,r in zip(w,[r for r in sample for _ in r["position"]["x"]],strict=True)
                                              if r["study"]==0)))
    return out


def metrics(rows,m):
    out={}
    for style in (False,True):
        p=[r["position"] for r in rows if r["strict"]==style]
        raw={k:[float(np.asarray(q["x"][0])/m[k]["scale"]@m[k]["w"]) for q in p] for k in HEADS}
        choose={k:[x>=MARGIN for x in raw[k]] for k in HEADS}
        equal={k:set(sorted(range(len(p)),key=lambda i:(-raw[k][i],i))[:sum(choose["balanced"])])
               for k in HEADS[:2]}
        c=Counter()
        for i,q in enumerate(p):
            pick=(False,True,choose["local"][i],choose["pooled"][i],i in equal["local"],i in equal["pooled"],
                  choose["balanced"][i])
            c["menus"]+=1
            c["tapes"]+=len(q["tapes"])
            c["diff_local"]+=pick[4]!=pick[6]
            c["diff_pooled"]+=pick[5]!=pick[6]
            for k,z in zip(ARMS,pick,strict=True):
                c[k+"_edits"]+=int(z)
                for j,t in enumerate(q["rollouts"]):
                    c[k]+=t[z][0]
                    c[k+("_first" if j<len(q["tapes"])//2 else "_second")]+=t[z][0]-t[0][0]
        out[str(int(style))]=dict(c)
    return out


def gate(result):
    return all(min(v["diff_local"],v["diff_pooled"])>=2 and v["balanced"]>=max(v[k] for k in ARMS[:-1])+2
               and min(v["balanced_first"],v["balanced_second"])>=0 for v in result.values())


def setup():
    init,pins=setup_ref.setup()
    pins["framework"]=pins.pop("job")
    pins["job"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return init,pins


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    p=a.output
    init,pins=setup()
    d=dict(seed=SEED,boards=BOARDS,quota=design.QUOTA,tapes=TAPES,files={},coverage={},gate=False,
           pins=pins,base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    hist_jobs=archive_jobs(pins)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        history=list(pool.map(hrow,hist_jobs,chunksize=2))
        d["archives"]={str(n):dict(menus=sum(r["study"]==n for r in history),
                        contrasts=sum(len(r["position"]["x"]) for r in history if r["study"]==n)) for n in PINS}
        d["files"]["corpus"]=core.write_raw(p.with_suffix(".corpus.json.gz"),history)
        print("fit-only archive corpus",d["archives"],flush=True)
        for fold in ("fit","hold"):
            data=list(pool.map(base.census,jobs(fold),chunksize=2))
            d["files"][fold+"_census"]=core.write_raw(p.with_suffix(f".{fold}-census.json.gz"),data)
            d["coverage"][fold]=design.coverage(data)
            sel=design.select(data,fold)
            print(fold,d["coverage"][fold],"selected",len(sel),flush=True)
            if not sel:
                d["decision"]=f"{fold}: insufficient local coverage"
                break
            rows=list(pool.map(label,((r,TAPES[fold]) for r in sel),chunksize=1))
            d["files"][fold+"_labels"]=core.write_raw(p.with_suffix(f".{fold}-labels.json.gz"),rows)
            if fold=="fit":
                m=fit(rows,history)
                path=p.with_suffix(".model.json")
                save(path,m)
                d["files"]["model"]=sha256(path.read_bytes()).hexdigest()
            d[fold]=metrics(rows,m)
            print(fold,d[fold],flush=True)
            if fold=="hold":
                d["gate"]=gate(d[fold])
                d["decision"]="Queue fresh 1008-game comparison" if d["gate"] else "No advancement from diagnostic"
        save(p,d)


if __name__=="__main__":
    main()
