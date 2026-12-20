"""Check settlement frontier archive provenance, fitting and exact paired replay."""
import argparse
from gzip import open as gzopen
from hashlib import sha256
import json
from pathlib import Path

from train_planning_v2 import save
import train_road_dice_hedge_rank as job

fw=job.framework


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
    job.configure()
    init,pins=job.setup()
    require(report["pins"]==pins,"Engine or job pin mismatch")
    job.ref.core.core.init(*init)
    model=json.loads(files["model"].read_bytes()) if "model" in files else None
    used_boards,used_tapes=set(),set()
    label_count={}
    replayed=0
    for fold in ("fit","hold"):
        if f"{fold}_census" not in files:
            require(not report["gate"] and fold=="hold","Missing census")
            break
        rows=read(files[f"{fold}_census"])
        require([tuple(r[k] for k in job.ref.KEYS) for r in rows]==fw.jobs(fold),"Wrong seat/order schedule")
        for r in rows:
            require(set(r["menus"]) <= {"hedge"},"Unexpected nomination bucket")
            if not r["menus"]:
                continue
            pos=r["menus"]["hedge"]
            actions,front,sites=pos["actions"],pos["front"],pos["sites"]
            require(len(actions)==len(front)==len(sites)==3,"Wrong three-way menu")
            require(len(set(map(str,actions)))==3 and actions[-1][0]=="road",
                    "Alternative must be a distinct new road")
            require(sites[-1] and front[-1][0]>max(front[0][0],front[1][0])+.04
                    and front[-1][2]+2>=max(front[0][2],front[1][2]),
                    "Proposal does not satisfy declared robustness/pip thresholds")
            require(all(0<=x[0]<=x[1] and x[2]>=0 for x in front),"Invalid site profile")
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
                        again=job.census(tuple(r[k] for k in job.ref.KEYS))
                        require(again==r,"Exact road hedge census replay mismatch")
                        cells.add(cell)
            replayed+=len(cells)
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
            require(all(len(ab)==3 and all(len(t)==2 and t[0] in (0,1) for t in ab) for ab in p["rollouts"]),
                    "Nonterminal or malformed records")
            key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+p["step"]
            require(p["tapes"]==list(range(key*16,key*16+job.TAPES[fold])),
                    "Tape IDs not derived from the exact position")
            t=set(p["tapes"])
            require(len(t)==job.TAPES[fold] and not t & used_tapes,"Tape reuse")
            used_tapes.update(t)
            cell=(q["strict"],q["bucket"])
            if cell not in cells:
                require(job.label((q,job.TAPES[fold]))==r,"Terminal replay mismatch")
                cells.add(cell)
                replayed+=1
        if fold=="fit":
            require(job.ref.fit_heads(data)==model,"Fit uses different data")
        m=fw.metrics(data,model)
        require(job.renamed(m)==report[fold],"Decision tallies mismatch")
        require(all(v["total"]["matched_edits"]==v["total"]["hedge_edits"] for v in report[fold].values()),
                "Different head edit budgets")
        if fold=="hold":
            require(fw.gate(m)==report["gate"],"Incorrect diagnostic gate")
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
