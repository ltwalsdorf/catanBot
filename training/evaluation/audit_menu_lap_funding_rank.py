"""Check settlement frontier archive provenance, fitting and exact paired replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from gzip import open as gzopen
from hashlib import sha256
import json
from pathlib import Path

from train_planning_v2 import save
import train_menu_lap_funding_rank as job

fw=job


def require(ok,message):
    if not ok:
        raise ValueError(message)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    with gzopen(p) as f:
        return json.load(f)


def audit(path):
    report=json.loads(path.read_bytes())
    files={}
    for key,h in report["files"].items():
        if key=="model":
            p=path.with_suffix(".model.json")
        else:
            fold,kind=key.split("_")
            p=path.with_suffix(f".{fold}-{kind}.json.gz")
        require(digest(p)==h,f"Archive hash mismatch: {key}")
        files[key]=p
    init,pins=job.setup()
    require(report["pins"]==pins,"Engine or job pin mismatch")
    job.core.core.init(*init)
    model=json.loads(files["model"].read_bytes()) if "model" in files else None
    used_boards,used_tapes=set(),set()
    label_count={}
    replayed=0
    replay_jobs=[]
    replay_expected=[]
    for fold in ("fit","hold"):
        if f"{fold}_census" not in files:
            require(not report["gate"] and fold=="hold","Missing census")
            break
        rows=read(files[f"{fold}_census"])
        require([tuple(r[k] for k in job.KEYS) for r in rows]==fw.jobs(fold),"Wrong seat/order schedule")
        for r in rows:
            for key,m in r["menus"].items():
                k=[a[0] for a in m["actions"]]
                require(key==m["key"]==m["stage"]+":"+"/".join(k)
                        and m["stage"] in job.STAGES and len(set(k))==3
                        and set(k)<=set(job.KINDS) and len(m["x"])==3
                        and len({len(u) for u in m["x"]})==1,"Invalid three-action menu")
        boards={r["seed"] for r in rows}
        require(not used_boards & boards,"Board overlap")
        used_boards.update(boards)
        require(report["coverage"][fold]==fw.coverage(rows),"Coverage mismatch")
        expected=fw.select(rows,fold)
        label_count[fold]=len(expected)
        if not expected:
            require(not report["gate"] and f"{fold}_labels" not in files,"Unexpected labels")
            for strict in (False,True):
                r=next(r for r in rows if r["strict"]==strict)
                require(job.census(tuple(r[k] for k in job.KEYS))==r,
                        "Exact menu census replay mismatch")
                replayed+=1
            break
        data=read(files[f"{fold}_labels"])
        require(len(data)==len(expected),"Incorrect label count")
        for strict in (False,True):
            selected=[q for q in data if q["strict"]==strict]
            require(len({q["seed"] for q in selected})==len(selected),"A board contributed twice to a lineup")

        cells=set()
        for r,q in zip(data,expected,strict=True):
            p=r["position"]
            require({**r,"position":{k:v for k,v in p.items() if k not in ("forecast","tapes","rollouts")}}==q,
                    "Label assigned to the wrong prefix")
            require(set(p["forecast"])=={"joint","independent"} and all(len(g)==3 and all(
                    len(h)==6 and all(0<=x<=1 for x in h) for h in g) for g in p["forecast"].values()),
                    "Invalid public funding forecast")
            require(len(p["tapes"])==len(p["rollouts"])==job.TAPES[fold],"Tape count mismatch")
            require(all(len(ab)==3 and all(len(t)==2 and t[0] in (0,1) for t in ab) for ab in p["rollouts"]),
                    "Nonterminal or malformed records")
            key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+p["step"]
            require(p["tapes"]==list(range(key*16,key*16+job.TAPES[fold])),
                    "Tape IDs not derived from the exact position")
            t=set(p["tapes"])
            require(len(t)==job.TAPES[fold] and not t & used_tapes,"Tape reuse")
            used_tapes.update(t)
            cell=(q["strict"],q["position"]["stage"])
            if cell not in cells:
                replay_jobs.append((q,job.TAPES[fold]))
                replay_expected.append(r)
                cells.add(cell)
        if fold=="fit":
            require(job.fit_models(data)==model,"Fit uses different data")
        m=fw.metrics(data,model)
        require(m==report[fold],"Decision tallies mismatch")
        require(all(v["bare_matched_edits"]==v["independent_matched_edits"]==v["joint_edits"] for v in report[fold].values()),
                "Different head edit budgets")
        if fold=="hold":
            require(fw.gate(m)==report["gate"],"Incorrect diagnostic gate")
    if replay_jobs:
        with ProcessPoolExecutor(4,initializer=job.core.core.init,initargs=init) as pool:
            for expected,actual in zip(replay_expected,pool.map(job.label,replay_jobs),strict=True):
                require(actual==expected,"Funding forecast or terminal replay mismatch")
                replayed+=1
    return dict(report_sha256=digest(path),boards=len(used_boards),labels=label_count,
                exact_menu_replays=replayed,passed=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    r=audit(a.input)
    save(a.output,r)
    print(r)
