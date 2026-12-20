"""Audit board and tape separation, score routes, fits and exact replays."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

from audit_menu_lap_funding_rank import digest,read,require
from train_planning_v2 import save
import train_future_scoring_flex_rank as job


def audit(path):
    d=json.loads(path.read_text())
    init,pins=job.setup()
    require(d["pins"]==pins and d["seed"]==job.SEED and d["boards"]==job.BOARDS
            and d["aux"]==job.AUX and d["window"]==job.WINDOW,"Wrong experiment configuration")
    f={k:path.with_suffix(".model.json" if k=="model" else "."+k.replace("_","-")+".json.gz") for k in d["files"]}
    for k,q in f.items():
        require(digest(q)==d["files"][k],"Archive hash mismatch")
    model=json.loads(f["model"].read_text()) if "model" in f else None
    boards,tapes=set(),set()
    replays=[]
    coverage=[]
    counts={}
    for fold in ("fit","hold"):
        if fold+"_census" not in f:
            require(fold=="hold" and not d["gate"],"Missing census")
            break
        rows=read(f[fold+"_census"])
        board0=job.SEED+2000*(fold=="hold")
        require([tuple(r[k] for k in job.KEYS) for r in rows]==[
            (board0+i,i%6,p,s) for i in range(job.BOARDS) for p in range(4) for s in (False,True)],
            "Seat/order schedule mismatch")
        group={r["seed"] for r in rows}
        require(not group&boards,"Fit/hold boards overlap")
        boards|=group
        require(job.design.coverage(rows)==d["coverage"][fold],"Coverage mismatch")
        sel=job.design.select(rows,fold)
        if not sel:
            require(not d["gate"] and fold+"_labels" not in f,"Ineligible labels")
            coverage.extend(next(r for r in rows if r["strict"]==s) for s in (False,True))
            break
        actual=read(f[fold+"_labels"])
        groups=set()
        seen=set()
        for r,q in zip(actual,sel,strict=True):
            p=r["position"]
            require({**r,"position":{k:v for k,v in p.items() if k not in ("tapes","rollouts")}}==q,
                    "Label prefix mismatch")
            a,b=(u[0] for u in p["actions"])
            require(a!=b and a in job.design.KINDS and b in job.design.KINDS and len(p["x"])==64,
                    "Bad legal action contrast metadata")
            bkey=(r["seed"],r["strict"])
            require(bkey not in seen,"Selected board repeats within a style")
            seen.add(bkey)
            k=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+p["step"]
            ids=list(range(16*k,16*k+job.TAPES[fold]))
            require(p["tapes"]==ids and not tapes.intersection(ids),"Tape ID mismatch")
            tapes.update(ids)
            require(len(ids)==len(p["rollouts"]),"Missing rollouts")
            for duo in p["rollouts"]:
                require(len(duo)==2,"Missing paired branch")
                for win,turn,steps in duo:
                    visits=[u[0] for u in steps]
                    require(win in (0,1) and len(steps)<=job.WINDOW and visits==sorted(set(visits))
                            and all(p["turn"]<i<=turn and (i-p["turn"])%4==0 and 0<=v<=15
                                    for i,v in steps),"Invalid legal scoring witness")
            key=r["strict"],p["stage"]
            if key not in groups:
                replays.append(((q,len(ids)),r))
                groups.add(key)
        counts[fold]=len(actual)
        if fold=="fit":
            require(job.fit(actual)==model,"Refit mismatch")
        m=job.metrics(actual,model)
        require(m==d[fold] and all(z["win_matched_edits"]==z["any_matched_edits"]==z["flex_edits"]
                                  for z in m.values()),"Outcome or edit budget mismatch")
        if fold=="hold":
            require(job.gate(m)==d["gate"],"Invalid diagnostic gate")
    with ProcessPoolExecutor(4,initializer=job.core.core.init,initargs=init) as pool:
        for (_,x),y in zip(replays,pool.map(job.label,[j for j,_ in replays]),strict=True):
            require(x==y,"Exact menu and scoring witness failed replay")
        for x,y in zip(coverage,pool.map(job.census,[tuple(r[k] for k in job.KEYS) for r in coverage]),
                       strict=True):
            require(x==y,"Exact census failed replay")
    return dict(passed=True,report_sha256=digest(path),boards=len(boards),matched_tapes=len(tapes),
                labels=counts,replayed_menus=len(replays),replayed_census=len(coverage))


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("--input",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True)
    p=a.parse_args()
    r=audit(p.input)
    save(p.output,r)
    print(r)
