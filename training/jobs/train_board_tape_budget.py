"""Compare more fitting boards with more tapes per board at equal rollout budget."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

import train_replayed_economic_corpus_rank as ref
from train_planning_v2 import save

SEED=49247000
BOARDS=60
TAPES=8
REPS=8
MARGIN=.02
CORPUS=Path("experiments/challengers/462/paired.corpus.json.gz")
PIN="ada2faf32b59b47cc894902442c372392783f8402fca583f63c436a5a24eea05"


def history():
    raw=CORPUS.read_bytes()
    if sha256(raw).hexdigest()!=PIN:
        raise ValueError("Wrong re-encoded fitting corpus")
    rows=json.loads(decompress(raw))
    legal={n:{r["seed"] for r in json.loads(decompress(Path(
        f"experiments/challengers/{n}/paired.fit-labels.json.gz").read_bytes()))}
        for n in ref.PINS}
    if len(rows)!=176 or any(r["seed"] not in legal[r["study"]] or len(r["position"]["rollouts"])!=6 for r in rows):
        raise ValueError("Archive is not the supported fitting-only corpus")
    return rows


def allocations(rows,rep):
    wide=[(r,range(3*(rep%2),3*(rep%2)+3)) for r in rows]
    groups=defaultdict(list)
    for r in rows:
        groups[r["study"],r["strict"],len(r["position"]["actions"])].append(r)
    deep=[]
    for key,group in sorted(groups.items()):
        # Group all seats of a board; the verified corpus has one per study/market.
        if len({r["seed"] for r in group})!=len(group) or len(group)%2:
            raise ValueError("Unsupported board block")
        order=sorted(group,key=lambda r:sha256(f"{SEED}/{rep//2}/{key[0]}/{r['seed']}".encode()).digest())
        half=len(order)//2
        deep.extend((r,range(6)) for r in order[half*(rep%2):half*(1+rep%2)])
    def budget(alloc):
        c=Counter()
        for r,ts in alloc:
            c[r["study"],r["strict"],len(r["position"]["actions"])]+=len(ts)*len(r["position"]["actions"])
        return c
    if budget(wide)!=budget(deep):
        raise ValueError("Different terminal branch budgets")
    return wide,deep,sum(budget(wide).values())


def fit(alloc):
    study=Counter((r["study"],r["strict"]) for r,_ in alloc)
    x,y,w=[],[],[]
    for r,ts in alloc:
        p=r["position"]
        for j,z in enumerate(p["x"],1):
            x.append(z)
            y.append(np.mean([p["rollouts"][t][j][0]-p["rollouts"][t][0][0] for t in ts]))
            w.append(1/(study[r["study"],r["strict"]]*len(p["x"])))
    x,y,w=map(np.asarray,(x,y,w))
    w/=w.sum()
    scale=np.maximum(.15,np.sqrt((x*x).T@w))
    u=x/scale
    beta=np.linalg.solve(u.T@(w[:,None]*u)+.65*np.eye(u.shape[1]),u.T@(w*y))
    return dict(scale=scale.tolist(),w=beta.tolist(),menus=len(alloc))


def train(rows):
    reps=[]
    for rep in range(REPS):
        wide,deep,budget=allocations(rows,rep)
        reps.append(dict(wide=fit(wide),deep=fit(deep),branches=budget))
    return dict(reps=reps,full=fit([(r,range(6)) for r in rows]))


def score(p,head):
    return float((np.asarray(p["x"][0])/head["scale"])@head["w"])


def measure(rows,heads):
    out={}
    for strict in (False,True):
        ps=[r["position"] for r in rows if r["strict"]==strict]
        repeats=[]
        for rep in heads["reps"]:
            pred={k:[score(p,m) for p in ps] for k,m in dict(wide=rep["wide"],deep=rep["deep"],full=heads["full"]).items()}
            use={k:{i for i,x in enumerate(z) if x>=MARGIN} for k,z in pred.items()}
            use["deep_equal"]=set(sorted(range(len(ps)),key=lambda i:(-pred["deep"][i],i))[:len(use["wide"])])
            c=Counter()
            loss=Counter()
            for i,p in enumerate(ps):
                t=np.asarray(p["rollouts"])[:,:,0]
                c["tapes"]+=len(t)
                c["natural"]+=int(t[:,0].sum())
                c["alternative"]+=int(t[:,1].sum())
                c["different"]+=int((i in use["wide"])!=(i in use["deep_equal"]))
                for k,edit in use.items():
                    j=int(i in edit)
                    c[k+"_edits"]+=j
                    c[k]+=int(t[:,j].sum())
                    for h,half in enumerate(np.split(t,2)):
                        c[f"{k}_half{h}"]+=int((half[:,j]-half[:,0]).sum())
                a,b=[float(np.mean(z[:,1]-z[:,0])) for z in np.split(t,2)]
                for k,z in pred.items():
                    loss[k]+=(z[i]-a)*(z[i]-b)
                loss["zero"]+=a*b
            repeats.append(dict(wins=dict(c),cross_tape_loss={k:v/len(ps) for k,v in loss.items()}))
        out[str(int(strict))]=repeats
    return out


def ready(held):
    return all(r[0]["wins"]["different"]>=2 and
               r[0]["wins"]["wide"]>=max(r[0]["wins"][k] for k in ("natural","alternative","deep","deep_equal","full"))+2
               and min(r[0]["wins"][f"wide_half{h}"] for h in (0,1))>=0
               and sum(z["wins"]["wide"]-z["wins"]["deep_equal"] for z in r)>=0
               for r in held.values())


def setup():
    ref.SEED=SEED
    ref.BOARDS=BOARDS
    init,pins=ref.setup()
    pins["encoder"]=pins.pop("job")
    pins["job"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return init,pins


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    p=a.output
    p.parent.mkdir(parents=True,exist_ok=True)
    init,pins=setup()
    history_rows=history()
    heads=train(history_rows)
    model=p.with_suffix(".model.json")
    save(model,heads)
    d=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,boards=BOARDS,
           corpus=PIN,pins=pins,fit_boards=len({r["seed"] for r in history_rows}),
           files={"model":sha256(model.read_bytes()).hexdigest()},gate=False)
    with ProcessPoolExecutor(a.workers,initializer=ref.core.core.init,initargs=init) as pool:
        rows=list(pool.map(ref.base.census,ref.jobs("hold"),chunksize=2))
        d["files"]["census"]=ref.core.write_raw(p.with_suffix(".census.json.gz"),rows)
        d["coverage"]=ref.design.coverage(rows)
        chosen=ref.design.select(rows,"hold")
        print(d["coverage"],len(chosen),flush=True)
        if chosen:
            held=list(pool.map(ref.label,((r,TAPES) for r in chosen)))
            d["files"]["labels"]=ref.core.write_raw(p.with_suffix(".labels.json.gz"),held)
            d["held"]=measure(held,heads)
            d["gate"]=ready(d["held"])
    d["decision"]="Queue untouched full-game comparison" if d["gate"] else "Diagnostic did not advance"
    save(p,d)
    print(d["decision"],flush=True)


if __name__=="__main__":
    main()
