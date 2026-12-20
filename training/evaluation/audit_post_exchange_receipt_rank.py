"""Verify naturally executed exchange provenance and exact branch replays."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

from simulator import Action
import train_post_exchange_receipt_rank as job
from audit_menu_lap_funding_rank import digest, read, require
from train_planning_v2 import save


def audit(p):
    report=json.loads(p.read_text())
    init,pins=job.setup()
    require(report["pins"]==pins,"Job or simulator mismatch")
    require(report["boards"]==job.BOARDS and report["seed"]==job.SEED,"Wrong board band")
    data_paths={}
    for k,h in report["files"].items():
        q=p.with_suffix(".model.json" if k=="model" else "."+k.replace("_","-")+".json.gz")
        require(digest(q)==h,"Invalid archive checksum")
        data_paths[k]=q
    m=json.loads(data_paths["model"].read_text()) if "model" in data_paths else None
    boards,tapes=set(),set()
    replay=[]
    census=[]
    label_counts={}
    for fold in ("fit","hold"):
        if fold+"_census" not in data_paths:
            require(fold=="hold" and not report["gate"],"Missing required census")
            break
        rows=read(data_paths[fold+"_census"])
        start=job.SEED+2000*(fold=="hold")
        req=[(start+i,i%6,p,s) for i in range(job.BOARDS) for p in range(4) for s in (False,True)]
        actual=[tuple(r[k] for k in job.KEYS) for r in rows]
        require(actual==req,"Incorrect opponent order or seat schedule")
        group={r[0] for r in actual}
        require(not group&boards,"Overlapping boards")
        boards|=group
        require(job.design.coverage(rows)==report["coverage"][fold],"Coverage accounting mismatch")
        for r in rows:
            for z in r["menus"].values():
                record=z["prior"]
                a,b=(Action(k,tuple(args)) for k,args in z["actions"])
                require(a!=b and a.kind in job.KINDS and b.kind in job.KINDS
                        and job.uses(a,record)!=job.uses(b,record)
                        and (record["step"]+1,record["seat"],record["turn"])==(z["step"],r["seat"],z["turn"])
                        and record["give"]!=record["take"] and 2<=record["rate"]<=4
                        and record["before"][record["give"]]>=record["rate"]
                        and len(z["x"])==19 and len(z["h"])==16,"Invalid receipt metadata or contrast")
        selected=job.design.select(rows,fold)
        if not selected:
            require(not report["gate"] and fold+"_labels" not in data_paths,"Labels despite missing coverage")
            for strict in (False,True):
                subset=[r for r in rows if r["strict"]==strict]
                census.append(next((r for r in subset if r["menus"]),subset[0]))
            break
        data=read(data_paths[fold+"_labels"])
        seen=set()
        for r,q in zip(data,selected,strict=True):
            z=r["position"]
            require({**r,"position":{k:v for k,v in z.items() if k not in ("tapes","rollouts")}}==q,
                    "Label without exact selected prefix")
            key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+z["step"]
            ids=list(range(key*16,key*16+job.TAPES[fold]))
            require(z["tapes"]==ids and not tapes.intersection(ids),"Incorrect or reused tapes")
            tapes.update(ids)
            require(len(z["tapes"])==len(z["rollouts"]) and all(len(r)==2 and all(
                    len(u)==2 and u[0] in (0,1) for u in r) for r in z["rollouts"]),"Incomplete terminal labels")
            cell=q["strict"],z["stage"]
            if cell not in seen:
                replay.append(((q,len(ids)),r))
                seen.add(cell)
        label_counts[fold]=len(data)
        if fold=="fit":
            require(job.fit(data)==m,"Refit mismatch")
        sums=job.metrics(data,m)
        require(sums==report[fold] and all(v["matched_edits"]==v["receipt_edits"] for v in sums.values()),
                "Outcome tally or edit matching mismatch")
        if fold=="hold":
            require(job.gate(sums)==report["gate"],"Wrong gate result")
    with ProcessPoolExecutor(4,initializer=job.core.core.init,initargs=init) as pool:
        for (_,expect),actual in zip(replay,pool.map(job.label,[j for j,_ in replay]),strict=True):
            require(actual==expect,"Exact menu/receipt/paired replay failed")
        for expect,actual in zip(census,pool.map(job.source_trace,[tuple(r[k] for k in job.KEYS) for r in census]),
                                 strict=True):
            require(actual==expect,"Exact census replay failed")
    return dict(passed=True,report_sha256=digest(p),boards=len(boards),labels=label_counts,
                matched_tapes=len(tapes),replayed_menus=len(replay),replayed_census=len(census))


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    d=audit(a.input)
    save(a.output,d)
    print(d)
