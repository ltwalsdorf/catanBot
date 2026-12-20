"""Audit off-turn offer selection, bounded public score labels and replay."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

from audit_menu_lap_funding_rank import digest,read,require
from train_planning_v2 import save
import train_offer_public_race_rank as job


def audit(p):
    d=json.loads(p.read_text())
    init,pins=job.setup()
    require(d["pins"]==pins and d["seed"]==job.SEED and d["boards"]==job.BOARDS
            and d["aux"]==job.AUX,"Configuration drift")
    f={k:p.with_suffix(".model.json" if k=="model" else "."+k.replace("_","-")+".json.gz") for k in d["files"]}
    for k,q in f.items():
        require(digest(q)==d["files"][k],"Archive checksum mismatch")
    model=json.loads(f["model"].read_text()) if "model" in f else None
    boards,tapes=set(),set()
    replays=[]
    census=[]
    counts={}
    for fold in ("fit","hold"):
        if fold+"_census" not in f:
            require(fold=="hold" and not d["gate"],"Unexplained missing census")
            break
        rows=read(f[fold+"_census"])
        offset=job.SEED+2000*(fold=="hold")
        require([tuple(r[k] for k in job.KEYS) for r in rows]==[
            (offset+i,i%6,p,s) for i in range(job.BOARDS) for p in range(4) for s in (False,True)],"Wrong seat/order schedule")
        group={r["seed"] for r in rows}
        require(not boards&group,"Fit and held boards overlap")
        boards|=group
        require(job.coverage(rows)==d["coverage"][fold],"Coverage mismatch")
        for r in rows:
            for q in r["menus"].values():
                m,target,_,_=q["offer"]
                a,b=[z[0] for z in q["actions"]]
                require(m==q["turn"]%4 and target==r["seat"] and target!=m
                        and a in ("accept","reject","counter")
                        and b==("reject" if a=="accept" else "accept")
                        and q["key"]==q["stage"]+":"+a+">"+b and len(q["x"])==35,
                        "Bad literal off-turn offer menu")
        sel=job.select(rows,fold)
        if not sel:
            require(not d["gate"] and fold+"_labels" not in f,"Incorrect unsupported labels")
            census.extend(next(r for r in rows if r["strict"]==s) for s in (False,True))
            break
        actual=read(f[fold+"_labels"])
        chosen=set()
        cells=set()
        for expect,r in zip(sel,actual,strict=True):
            q=r["position"]
            require({**r,"position":{k:v for k,v in q.items() if k not in ("tapes","rollouts")}}==expect,
                    "Label assigned to wrong menu")
            key=(r["seed"],r["strict"])
            require(key not in chosen,"One board counted twice")
            chosen.add(key)
            t=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+q["step"]
            ids=list(range(16*t,16*t+job.TAPES[fold]))
            require(q["tapes"]==ids and not set(ids)&tapes,"Duplicate or inconsistent tape IDs")
            tapes.update(ids)
            horizon=q["turn"]+(r["seat"]-q["offer"][0])%4+1
            require(len(q["rollouts"])==len(ids),"Wrong label count")
            for ab in q["rollouts"]:
                require(len(ab)==2,"Missing matched branch")
                for w,terminal,closed,immediate,stamp,reached,own,maker in ab:
                    require(w in (0,1) and closed in (0,1)
                            and q["turn"]<=stamp<=terminal and stamp==min(terminal,horizon)
                            and reached==int(stamp==horizon)
                            and all(-10<=z<=10 for z in (immediate,own,maker)),
                            "Invalid checkpoint, closure or score change")
            cell=(r["strict"],q["stage"])
            if cell not in cells:
                replays.append(((expect,len(ids)),r))
                cells.add(cell)
        counts[fold]=len(actual)
        if fold=="fit":
            require(job.fit(actual)==model,"Refit mismatch")
        m=job.metrics(actual,model)
        require(m==d[fold] and all(q["race_edits"]==q["own_matched_edits"]==q["terminal_matched_edits"]
                                  for q in m.values()),"Incorrect metrics or comparator setup")
        if fold=="hold":
            require(job.gate(m)==d["gate"],"Incorrect gate verdict")
    with ProcessPoolExecutor(4,initializer=job.core.core.init,initargs=init) as pool:
        for (_,u),v in zip(replays,pool.map(job.label,[j for j,_ in replays]),strict=True):
            require(u==v,"Exact trade and public progress replay failed")
        for u,v in zip(census,pool.map(job.trace,[tuple(r[k] for k in job.KEYS) for r in census]),strict=True):
            require(u==v,"Exact source census failed replay")
    return dict(passed=True,report_sha256=digest(p),boards=len(boards),matched_tapes=len(tapes),
                labels=counts,replayed=len(replays),replayed_census=len(census))


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("--input",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True)
    p=a.parse_args()
    r=audit(p.input)
    save(p.output,r)
    print(r)
