"""Learn whether to defer a natural city or settlement on three legal branches."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
from train_planning_v2 import save
import train_point_triads as point

choice=point.choice
SEED=46547000
BOARDS=54
QUOTA={"fit":9,"hold":8}
TAPES={"fit":6,"hold":8}
ARCHIVE=Path("experiments/challengers/445/paired.fit-census.json.gz")
DONOR=Path("experiments/challengers/444/paired.model.json")
PIN={
    "archive":"d692017c2dec1197e830830026c491e0575bfb7f257fd71747ac2109726a8004",
    "donor":"7b847492479b7dc9bfcc4d5130a2e1cdfe1e43d69da9b410b6bc83f753a06013",
}


def setup():
    init,pins=point.setup()
    content={k:f.read_bytes() for k,f in (("archive",ARCHIVE),("donor",DONOR))}
    if {k:sha256(b).hexdigest() for k,b in content.items()}!=PIN:
        raise ValueError("Unexpected immutable fit inputs")
    pins.update(PIN,job=sha256(Path(__file__).read_bytes()).hexdigest())
    return init,pins,json.loads(gzip.decompress(content["archive"])),json.loads(content["donor"])


def schedule(rows,fold):
    chosen=[]
    for strict in (False,True):
        used=set()
        for bucket in (f"{k}/natural" for k in point.KINDS):
            counts=Counter()
            while counts["n"]<QUOTA[fold]:
                valid=[r for r in rows if r["strict"]==strict and r["seed"] not in used and bucket in r["menus"]]
                if not valid:
                    return []
                def key(r):
                    p=r["menus"][bucket]
                    return (counts["paid",p["actions"][1][0]],counts["standing",p["standing"]],
                            counts["seat",r["seat"]]+counts["order",r["order"]],
                            sha256(f'{r["seed"]}/{r["seat"]}/{bucket}/{strict}'.encode()).digest())
                r=min(valid,key=key)
                p=r["menus"][bucket]
                used.add(r["seed"])
                counts.update(("n",("paid",p["actions"][1][0]),("standing",p["standing"]),
                               ("seat",r["seat"]),("order",r["order"])))
                chosen.append({**{k:r[k] for k in point.fw.KEYS},"bucket":bucket,"position":p})
    return chosen


def jobs():
    return [(SEED+i,i%6,s,b) for i in range(BOARDS) for s in range(4) for b in (False,True)]


def scores(rows,model,k):
    return np.asarray([choice.triple.inputs(r["position"]) for r in rows])/model["scale"] @ model[k]


def alternatives(x):
    return np.argmax(x,axis=1)+1


def ranking(x,n):
    return set(sorted(range(len(x)),key=lambda i:(-max(x[i]),i))[:n])


def metrics(rows,model,donor):
    result={}
    for strict in (False,True):
        g=[r for r in rows if r["strict"]==strict]
        ridge=scores(g,model,"ridge")
        focused=scores(g,model,"logistic")
        other=scores(g,donor,"logistic")
        priority={i for i in range(len(g)) if max(focused[i])>=choice.MARGIN}
        matched=ranking(ridge,len(priority))
        transfer_matched=ranking(other,len(priority))
        alts={k:alternatives(x) for k,x in (("ridge",ridge),("focused",focused),("donor",other))}
        totals=Counter()
        families={p:Counter() for p in point.KINDS}
        for i,r in enumerate(g):
            picks=dict(natural=0,paid=1,wait=2,
                       ridge=int(alts["ridge"][i]) if max(ridge[i])>=choice.MARGIN else 0,
                       ridge_matched=int(alts["ridge"][i]) if i in matched else 0,
                       donor=int(alts["donor"][i]) if max(other[i])>=choice.MARGIN else 0,
                       donor_matched=int(alts["donor"][i]) if i in transfer_matched else 0,
                       focused=int(alts["focused"][i]) if i in priority else 0)
            p=r["position"]
            family=r["bucket"].split("/")[0]
            for c in (totals,families[family]):
                c.update(menus=1,different_from_donor=int(picks["focused"]!=picks["donor_matched"]),
                         different_from_ridge=int(picks["focused"]!=picks["ridge_matched"]))
                for k,a in picks.items():
                    c[k+"_edits"]+=int(a!=0)
                for j,y in enumerate(p["outcomes"]):
                    c["tapes"]+=1
                    half="_first" if j<len(p["outcomes"])//2 else "_second"
                    for k,a in picks.items():
                        c[k]+=y[a][0]
                        c[k+half]+=y[a][0]
        result[str(int(strict))]=dict(total=dict(totals),by_family={k:dict(c) for k,c in families.items()})
    return result


def gate(m):
    for panel in m.values():
        c=panel["total"]
        if c["focused_edits"]<4 or min(c["different_from_ridge"],c["different_from_donor"])<4:
            return False
        if c["focused"]<max(c[k] for k in ("natural","paid","wait","ridge","ridge_matched","donor","donor_matched"))+2:
            return False
        if any(c["focused"+h]<c["natural"+h] for h in ("_first","_second")):
            return False
        if any(d["focused"]<d["natural"] for d in panel["by_family"].values()):
            return False
    return True


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    p=a.output
    p.parent.mkdir(parents=True,exist_ok=True)
    init,pins,old,donor=setup()
    report=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,
            boards=BOARDS,tapes=TAPES,quota=QUOTA,pins=pins,coverage={"fit":point.coverage(old)},files={},gate=False)
    def raw(name,rows):
        report["files"][name]=point.core.write_raw(p.with_suffix(f".{name}.json.gz"),rows)
    with ProcessPoolExecutor(a.workers,initializer=point.core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            rows=old if fold=="fit" else list(pool.map(point.census,jobs(),chunksize=3))
            if fold=="hold":
                if {r["seed"] for r in rows}&{r["seed"] for r in old}:
                    raise ValueError("Holdout overlaps archived fitting boards")
                raw("hold-census",rows)
                report["coverage"][fold]=point.coverage(rows)
            chosen=schedule(rows,fold)
            print(fold,report["coverage"][fold],len(chosen),flush=True)
            if not chosen:
                break
            data=list(pool.map(point.label,((r,TAPES[fold]) for r in chosen)))
            raw(fold+"-labels",data)
            if fold=="fit":
                model=choice.fit(data)
                m=p.with_suffix(".model.json")
                save(m,model)
                report["files"]["model"]=sha256(m.read_bytes()).hexdigest()
            report[fold]=metrics(data,model,donor)
            print(fold,{k:v["total"] for k,v in report[fold].items()},flush=True)
            if fold=="hold":
                report["gate"]=gate(report[fold])
    report["decision"]=("Queue independent full-game validation" if report["gate"] else
                        "No advancement from terminal diagnostic" if "hold" in report else
                        "Insufficient board-distinct point menus")
    save(p,report)


if __name__=="__main__":
    main()
