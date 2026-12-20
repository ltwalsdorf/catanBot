"""Measure Graph Imitation's within-kind and cross-kind legal proposals."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import train_cross_architecture_proposals as ref
from train_expert_disagreement import locked,predict
from train_planning_v2 import save

SEED=45547000
BOARDS=108
KEYS=ref.KEYS
BUCKETS=("cross","within")
QUOTA={"fit":10,"hold":8}
TAPES={"fit":6,"hold":10}


def partition(p):
    return "within" if p["actions"][1][0]==p["actions"][2][0] else "cross"


def census(keys):
    s=ref.core.source(*keys)
    case={}
    for i in range(20000):
        if s.game.winner is not None or len(case)==len(BUCKETS):
            return {**dict(zip(KEYS,keys,strict=True)),"menus":case}
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and not guard and not locked(bot):
            p=ref.capture(bot,v,a,i,{"frozen":None},keys[0]).get("graph")
            if p:
                case.setdefault(partition(p),p)
        s.advance(a)
    raise ValueError("Unfinished source")


def jobs(fold):
    off=0 if fold=="fit" else 2000
    return [(SEED+off+i,i%6,p,s) for i in range(BOARDS) for p in range(4) for s in (False,True)]


def coverage(rows):
    return {str(int(s)):{b:dict(games=sum(b in r["menus"] for r in rows if r["strict"]==s),
                             boards=len({r["seed"] for r in rows if r["strict"]==s and b in r["menus"]}))
                       for b in BUCKETS} for s in (False,True)}


def select(rows,fold):
    result=[]
    for strict in (False,True):
        used=set()
        for b in BUCKETS:
            counts=Counter()
            for _ in range(QUOTA[fold]):
                eligible=[r for r in rows if r["strict"]==strict and r["seed"] not in used and b in r["menus"]]
                if not eligible:
                    return []
                r=min(eligible,key=lambda q:(counts["seat",q["seat"]]+counts["order",q["order"]],
                            sha256(f'{b}/{q["seed"]}/{q["seat"]}'.encode()).digest()))
                used.add(r["seed"])
                counts.update([("seat",r["seat"]),("order",r["order"])])
                result.append({**{k:r[k] for k in KEYS},"bucket":b,"position":r["menus"][b]})
    return result


def label(job):
    r,n=job
    if partition(r["position"])!=r["bucket"]:
        raise ValueError("Proposal misclassified")
    return {**ref.label(({**r,"bucket":"graph"},n)),"bucket":r["bucket"]}


def metrics(rows,m):
    result={}
    for strict in (False,True):
        total=Counter()
        cells={}
        for bucket in BUCKETS:
            c=Counter()
            sample=[r["position"] for r in rows if r["strict"]==strict and r["bucket"]==bucket]
            raw=[predict(m["score"],p["x"][0]) for p in sample]
            use={i for i,p in enumerate(sample) if predict(m["donor"],p["x"][1])>=ref.MARGIN}
            matched=set(sorted(range(len(sample)),key=lambda i:(-raw[i],i))[:len(use)])
            c["different_budget_matched"]+=len(use-matched)
            for i,p in enumerate(sample):
                picks=dict(score=1 if raw[i]>=ref.MARGIN else 0, graph=2 if i in use else 0,
                           matched=1 if i in matched else 0)
                c["positions"]+=1
                c["pairs"]+=len(p["rollouts"])
                for h,j in picks.items():
                    c[h+"_edits"]+=int(j!=0)
                for k,t in enumerate(p["rollouts"]):
                    for j,h in enumerate(("anchor","fixed_score","fixed_graph")):
                        c[h]+=t[j][0]
                    for h,j in picks.items():
                        c[h]+=t[j][0]
                        c[h+("_first" if k<len(p["rollouts"])//2 else "_second")]+=t[j][0]-t[0][0]
            cells[bucket]=dict(c)
            for k,v in c.items():
                total[k]+=v
        result[str(int(strict))]=dict(total=dict(total),cells=cells)
    return result


def gate(metrics):
    return all(c["graph_edits"]>=4 and c["graph"]>=max(c[k] for k in
             ("anchor","fixed_score","fixed_graph","score","matched"))+2 and
             min(c["graph_first"],c["graph_second"])>=0 for c in (v["total"] for v in metrics.values()))


def setup():
    d=Path("docs")
    cat={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    champ,graph=[(d/cat[k]["path"]).read_bytes() for k in (ref.core.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=ref.core.PIN:
        raise ValueError("Wrong incumbent")
    pins={k:sha256(b).hexdigest() for k,b in dict(champion=champ,graph=graph,simulator=Path("simulator.py").read_bytes(),
               job=Path(__file__).read_bytes(),proposal=Path(ref.__file__).read_bytes()).items()}
    return (str(d/"runtime"),json.loads(champ),graph),pins


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    path=a.output
    path.parent.mkdir(parents=True,exist_ok=True)
    init,pins=setup()
    out=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),boards=BOARDS,seed=SEED,quota=QUOTA,
             tapes=TAPES,files={},coverage={},pins=pins,gate=False)
    with ProcessPoolExecutor(a.workers,initializer=ref.core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(census,jobs(fold),chunksize=2))
            out["files"][fold+"_census"]=ref.core.write_raw(path.with_suffix(f".{fold}-census.json.gz"),rows)
            out["coverage"][fold]=coverage(rows)
            selection=select(rows,fold)
            print(fold,out["coverage"][fold],"selected",len(selection),flush=True)
            if not selection:
                out["decision"]=f"{fold}: insufficient independent opportunities"
                break
            data=list(pool.map(label,((r,TAPES[fold]) for r in selection),chunksize=1))
            out["files"][fold+"_labels"]=ref.core.write_raw(path.with_suffix(f".{fold}-labels.json.gz"),data)
            if fold=="fit":
                m=ref.fit_heads(data)
                modelpath=path.with_suffix(".model.json")
                save(modelpath,m)
                out["files"]["model"]=sha256(modelpath.read_bytes()).hexdigest()
            out[fold]=metrics(data,m)
            print(fold,out[fold],flush=True)
            if fold=="hold":
                out["gate"]=gate(out[fold])
                out["decision"]="Queue prospective 1008-game comparison" if out["gate"] else "Graph proposals did not clear paired diagnostic"
    save(path,out)


if __name__=="__main__":
    main()
