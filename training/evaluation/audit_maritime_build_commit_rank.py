"""Independently validate archive partitions, matching, labels and selected replays."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import train_maritime_build_commit_rank as job
from audit_menu_lap_funding_rank import digest, read, require
from train_planning_v2 import save


def audit(p):
    report=json.loads(p.read_text())
    report_hash=digest(p)
    init,pins=job.setup()
    require(pins==report["pins"],"Different job or simulator")
    require(report["boards"]==job.BOARDS and report["seed"]==job.SEED,"Wrong sampling config")
    paths={key:(p.with_suffix(".model.json") if key=="model"
               else p.with_suffix("."+key.replace("_","-")+".json.gz"))
           for key in report["files"]}
    for key,q in paths.items():
        require(digest(q)==report["files"][key],"Wrong file hash")
    model=json.loads(paths["model"].read_text()) if "model" in paths else None
    boards,tapes=set(),set()
    expected_replays=[]
    replay_jobs=[]
    censuses=[]
    labeled={}
    for fold in ("fit","hold"):
        if fold+"_census" not in paths:
            require(fold=="hold" and not report["gate"],"Missing census")
            break
        rows=read(paths[fold+"_census"])
        actual=[tuple(r[f] for f in job.KEYS) for r in rows]
        shift=2000 if fold=="hold" else 0
        target=[(job.SEED+shift+i,i%6,p,s) for i in range(job.BOARDS)
                for p in range(4) for s in (False,True)]
        require(actual==target,"Wrong seed, seats or opponent permutations")
        group={r[0] for r in actual}
        require(not group&boards,"Board leakage")
        boards|=group
        require(job.design.coverage(rows)==report["coverage"][fold],"Coverage mismatch")
        for r in rows:
            for k,menu in r["menus"].items():
                a,b,c=(act[0] for act in menu["actions"])
                require(b=="bank" and c in job.BUILDS and a in job.design.KINDS
                        and k==menu["stage"]+":"+a+"/"+c and len(menu["x"])==13,
                        "Malformed package")
        selected=job.design.select(rows,fold)
        if not selected:
            require(not report["gate"] and fold+"_labels" not in paths,"Uncovered labels")
            for strict in (False,True):
                q=next((r for r in rows if r["strict"]==strict and r["menus"]),
                       next(r for r in rows if r["strict"]==strict))
                censuses.append(q)
            break
        data=read(paths[fold+"_labels"])
        cells=set()
        for r,q in zip(data,selected,strict=True):
            p=r["position"]
            require({**r,"position":{a:b for a,b in p.items() if a not in ("tapes","rollouts")}}==q,
                    "Label and menu pairing mismatch")
            key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+p["step"]
            ids=list(range(key*16,key*16+job.TAPES[fold]))
            require(p["tapes"]==ids and not set(ids)&tapes,"Tape mismatch or leakage")
            tapes.update(ids)
            require(len(p["rollouts"])==len(ids),"Missing terminal outcomes")
            for a,b,c in p["rollouts"]:
                require(len(a)==len(b)==2 and len(c)==4 and all(x[0] in (0,1) for x in (a,b,c))
                        and all(x in (0,1) for x in c[2:])
                        and (not c[2] or c[3]) and (c[2] or c[:2]==b)
                        and (p["actions"][0]!=p["actions"][1] or a==b),"Invalid matched package outcomes")
            cell=r["strict"],p["stage"]
            if cell not in cells:
                replay_jobs.append((q,len(ids)))
                expected_replays.append(r)
                cells.add(cell)
        require(all(len({r["seed"] for r in data if r["strict"]==s})==2*job.design.QUOTA[fold]
                    for s in (False,True)),"Selected duplicated board")
        labeled[fold]=len(data)
        if fold=="fit":
            require(job.fit(data)==model,"Refit mismatch")
        require(job.metrics(data,model)==report[fold],"Outcome accounting mismatch")
        if fold=="hold":
            require(job.gate(report[fold])==report["gate"],"Diagnostic advancement mismatch")
    with ProcessPoolExecutor(4,initializer=job.core.core.init,initargs=init) as pool:
        for q,a in zip(expected_replays,pool.map(job.label,replay_jobs),strict=True):
            require(q==a,"Exact package replay failed")
        for q,a in zip(censuses,pool.map(job.census,[tuple(r[k] for k in job.KEYS) for r in censuses]),strict=True):
            require(q==a,"Exact source census replay failed")
    return dict(passed=True,report_sha256=report_hash,boards=len(boards),labels=labeled,
                replayed_menu=len(expected_replays),replayed_census=len(censuses),matched_tapes=len(tapes))


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    result=audit(args.input)
    save(args.output,result)
    print(result)
