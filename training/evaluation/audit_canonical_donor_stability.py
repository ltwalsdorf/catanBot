"""Check canonical donor stability archive provenance, fitting and exact paired replay."""
import argparse
from gzip import open as gzopen
from hashlib import sha256
import json
from pathlib import Path

from train_planning_v2 import save
import train_canonical_donor_stability as job

fw=job.fw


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
        if key=="donor":
            p=path.with_suffix(".donor.json.gz")
        elif key=="model":
            p=path.with_suffix(".model.json")
        else:
            fold,kind=key.split("_")
            p=path.with_suffix(f".{fold}-{kind}.json.gz")
        require(digest(p)==h,f"Archive hash mismatch: {key}")
        files[key]=p
    job.configure()
    init,pins=job.setup()
    require(report["pins"]==pins,"Engine or job pin mismatch")
    job.core.core.init(*init)
    model=json.loads(files["model"].read_bytes()) if "model" in files else None
    donors=read(files["donor"])
    pinned=job.read_donors()
    require([r for x in pinned for r in job.replay_donor(x)]==donors,
            "Canonical donor replay mismatch")
    used_boards,used_tapes={r["seed"] for r in donors},set()
    label_count={}
    replayed=0
    for fold in ("fit","hold"):
        if f"{fold}_census" not in files:
            require(not report["gate"] and fold=="hold","Missing census")
            break
        rows=read(files[f"{fold}_census"])
        require([tuple(r[k] for k in job.KEYS) for r in rows]==fw.jobs(fold),"Wrong seat/order schedule")
        boards={r["seed"] for r in rows}
        require(not used_boards & boards,"Board overlap")
        used_boards.update(boards)
        require(report["coverage"][fold]==fw.coverage(rows),"Coverage mismatch")
        expected=fw.select(rows,fold)
        label_count[fold]=len(expected)
        if not expected:
            require(not report["gate"] and f"{fold}_labels" not in files,"Unexpected labels")
            cells=set()
            for r in rows:
                for bucket in r["menus"]:
                    cell=(r["strict"],bucket)
                    if cell not in cells:
                        again=job.census(tuple(r[k] for k in job.KEYS))
                        require(again==r,"Exact source census replay mismatch")
                        cells.add(cell)
            replayed+=len(cells)
            for strict in (False,True):
                r=next((r for r in rows if r["strict"]==strict and not r["menus"]),None)
                if r is not None:
                    require(job.census(tuple(r[k] for k in job.KEYS))==r,"Negative source census changed")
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
            require({**r,"position":{k:v for k,v in p.items() if k not in ("tapes","rollouts")}}==q,
                    "Label assigned to the wrong prefix")
            require(len(p["tapes"])==len(p["rollouts"])==job.TAPES[fold],"Tape count mismatch")
            require(all(len(ab)==2 and all(len(t)==3 and t[0] in (0,1) and t[1]>=p["turn"] and t[2] in (None,0,1) for t in ab) for ab in p["rollouts"]),
                    "Nonterminal or malformed records")
            t=set(p["tapes"])
            require(len(t)==job.TAPES[fold] and not t & used_tapes,"Tape reuse")
            used_tapes.update(t)
            cell=(q["strict"],q["bucket"])
            if cell not in cells:
                require(job.labels((q,job.TAPES[fold]))==r,"Terminal replay mismatch")
                cells.add(cell)
                replayed+=1
        if fold=="fit":
            require(job.fit_heads(data,donors)==model,"Fit uses different data")
        m=job.metrics(data,model)
        require(m==report[fold],"Decision tallies mismatch")
        require(all(v["matched_edits"]==v["stable_edits"] for v in report[fold].values()),
                "Different head edit budgets")
        if fold=="hold":
            require(job.gate(m)==report["gate"],"Incorrect diagnostic gate")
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
