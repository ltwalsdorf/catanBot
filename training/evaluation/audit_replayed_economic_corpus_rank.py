"""Recreate the fit-only corpus, model weights, and witnessed paired samples."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

from audit_menu_lap_funding_rank import digest,read,require
from train_planning_v2 import save
import train_replayed_economic_corpus_rank as job


def audit(p):
    d=json.loads(p.read_text())
    init,pins=job.setup()
    require(d["pins"]==pins and d["seed"]==job.SEED and d["boards"]==job.BOARDS,"Bad run pins")
    f={k:p.with_suffix(".model.json" if k=="model" else "."+k.replace("_","-")+".json.gz") for k in d["files"]}
    for k,q in f.items():
        require(digest(q)==d["files"][k],"File hash mismatch")
    original=job.archive_jobs(pins)
    archived=read(f["corpus"])
    verify_archive=[]
    hist_tapes=set()
    hist_seeds=set()
    seen=set()
    for ((n,x),y) in zip(original,archived,strict=True):
        p0,p1=x["position"],y["position"]
        require(n==y["study"] and all(x[k]==y[k] for k in job.KEYS)
                and all(p0[k]==p1[k] for k in ("actions","step","turn","tapes","stage"))
                and p1["rollouts"]==[[g[:2] for g in z] for z in p0["rollouts"]]
                and len(p1["x"])==len(p1["actions"])-1 and all(len(u)==64 for u in p1["x"]),
                "Archive extraction or source order mismatch")
        t=set(p1["tapes"])
        require(len(t)==len(p1["tapes"]) and not t&hist_tapes,"Duplicate archived tape")
        hist_tapes|=t
        hist_seeds.add(x["seed"])
        cell=(n,x["strict"])
        if cell not in seen:
            verify_archive.append((n,x))
            seen.add(cell)
    m=json.loads(f["model"].read_text()) if "model" in f else None
    boards=set()
    tapes=set(hist_tapes)
    redo=[]
    census=[]
    counts={}
    for fold in ("fit","hold"):
        if fold+"_census" not in f:
            require(fold=="hold" and not d["gate"],"Missing required census")
            break
        rows=read(f[fold+"_census"])
        s=job.SEED+2000*(fold=="hold")
        require([tuple(r[k] for k in job.KEYS) for r in rows]==[
            (s+i,i%6,p,b) for i in range(job.BOARDS) for p in range(4) for b in (False,True)],
            "Wrong fresh board, seat, opponent cycle")
        group={r["seed"] for r in rows}
        require(not group&(boards|hist_seeds),"Historical or same-run board overlap")
        boards|=group
        require(job.design.coverage(rows)==d["coverage"][fold],"Coverage mismatch")
        sel=job.design.select(rows,fold)
        if not sel:
            require(not d["gate"] and fold+"_labels" not in f,"Unsupported labels")
            census.extend(next(r for r in rows if r["strict"]==s) for s in (False,True))
            break
        data=read(f[fold+"_labels"])
        cells=set()
        seenboards=set()
        for q,r in zip(sel,data,strict=True):
            z=r["position"]
            y={k:v for k,v in z.items() if k not in ("tapes","rollouts")}
            y["x"],=y["x"]
            require({**{k:r[k] for k in job.KEYS},"position":y}==q and r["study"]==0,
                    "Fresh exact prefix mismatch")
            key=r["strict"],r["seed"]
            require(key not in seenboards,"Board repetition")
            seenboards.add(key)
            ids=job.design.tapes(r,job.TAPES[fold])
            require(z["tapes"]==ids and not set(ids)&tapes
                    and len(z["rollouts"])==len(ids)
                    and all(len(t)==2 and all(len(g)==2 and g[0] in (0,1) for g in t) for t in z["rollouts"]),
                    "Fresh tape or terminal record mismatch")
            tapes.update(ids)
            cell=r["strict"],z["stage"]
            if cell not in cells:
                redo.append(((q,len(ids)),r))
                cells.add(cell)
        counts[fold]=len(data)
        if fold=="fit":
            require(m==job.fit(data,archived) and abs(m["balanced"]["local_weight"]-.5)<1e-12
                    and abs(m["local"]["local_weight"]-1)<1e-12,"Refit or study weights changed")
        metric=job.metrics(data,m)
        require(metric==d[fold] and all(c["balanced_edits"]==c["local_matched_edits"]==c["pooled_matched_edits"]
                                       for c in metric.values()),"Metrics or equal-edit budgets fail")
        if fold=="hold":
            require(job.gate(metric)==d["gate"],"Incorrect diagnostic gate")
    with ProcessPoolExecutor(6,initializer=job.core.core.init,initargs=init) as pool:
        for x,y in zip(archived,pool.map(job.hrow,original,chunksize=2),strict=True):
            require(x==y,"Exact reconstructed feature corpus differs")
        for (_,q),r in zip(redo,pool.map(job.label,[j for j,_ in redo]),strict=True):
            require(q==r,"Fresh exact paired replay failed")
        for q,r in zip(census,pool.map(job.base.census,[tuple(r[k] for k in job.KEYS) for r in census]),strict=True):
            require(q==r,"Fresh exact census failed")
    job.core.core.init(*init)
    for n,r in verify_archive:
        s,a,_=job.exact(r,n)
        x=r["position"]
        require([job.branch(s,m,x["tapes"][0],r["seat"]) for m in a]==[z[:2] for z in x["rollouts"][0]],
                "Failed exact archived terminal tape")
    return dict(passed=True,report_sha256=digest(p),boards=len(boards),fresh_labels=counts,
                archive_boards=len(hist_seeds),archive_menus=len(archived),archive_tape_replays=len(verify_archive),
                fresh_replays=len(redo),fresh_census_replays=len(census))


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("--input",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True)
    q=a.parse_args()
    d=audit(q.input)
    save(q.output,d)
    print(d)
