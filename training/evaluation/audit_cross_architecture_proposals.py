"""Check cross-architecture archive provenance, fitting and exact paired replay."""
import argparse
from gzip import open as gzopen
from hashlib import sha256
import json
from pathlib import Path

from train_planning_v2 import save
import train_cross_architecture_proposals as job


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
    d=Path("docs")
    cat={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    champ,graph=[(d/cat[k]["path"]).read_bytes() for k in (job.core.CONTROL,"graph-imitation")]
    pins=dict(champion=sha256(champ).hexdigest(),graph=sha256(graph).hexdigest(),
              simulator=digest(Path("simulator.py")),job=digest(Path(job.__file__)))
    require(report["pins"]==pins and pins["champion"]==job.core.PIN,"Engine or job pin mismatch")
    job.core.core.init(str(d/"runtime"),json.loads(champ),graph)
    model=json.loads(files["model"].read_bytes()) if "model" in files else None
    used_boards,used_tapes=set(),set()
    label_count={}
    replayed=0
    for fold in ("fit","hold"):
        if f"{fold}_census" not in files:
            require(not report["gate"] and fold=="hold","Missing census")
            break
        rows=read(files[f"{fold}_census"])
        start=job.SEED+2000*int(fold=="hold")
        expected_keys=[(start+i,i%6,p,s) for i in range(job.BOARDS) for p in range(4) for s in (False,True)]
        require([tuple(r[k] for k in job.KEYS) for r in rows]==expected_keys,"Wrong seat/order schedule")
        boards={r["seed"] for r in rows}
        require(not used_boards & boards,"Board overlap")
        used_boards.update(boards)
        require(report["counts"][fold]==job.coverage(rows),"Coverage mismatch")
        expected=job.select(rows,fold)
        label_count[fold]=len(expected)
        if not expected:
            require(not report["gate"] and f"{fold}_labels" not in files,"Unexpected labels")
            cells=set()
            for r in rows:
                for bucket in r["menus"]:
                    cell=(r["strict"],bucket)
                    if cell not in cells:
                        again=job.census(tuple(r[k] for k in job.KEYS))
                        require(again==r,"Exact donor census replay mismatch")
                        cells.add(cell)
            replayed+=len(cells)
            break
        data=read(files[f"{fold}_labels"])
        require(len(data)==len(expected),"Incorrect label count")
        cells=set()
        for r,q in zip(data,expected,strict=True):
            p=r["position"]
            require({**r,"position":{k:v for k,v in p.items() if k not in ("tapes","rollouts")}}==q,
                    "Label assigned to the wrong prefix")
            require(len(p["tapes"])==len(p["rollouts"])==job.TAPES[fold],"Tape count mismatch")
            require(all(len(ab)==3 and all(len(t)==2 and t[0] in (0,1) for t in ab) for ab in p["rollouts"]),
                    "Nonterminal or malformed records")
            t=set(p["tapes"])
            require(len(t)==job.TAPES[fold] and not t & used_tapes,"Tape reuse")
            used_tapes.update(t)
            cell=(q["strict"],q["bucket"])
            if cell not in cells:
                require(job.label((q,job.TAPES[fold]))==r,"Terminal replay mismatch")
                cells.add(cell)
                replayed+=1
        if fold=="fit":
            require(job.fit_heads(data)==model,"Fit uses different data")
        require(job.metrics(data,model)==report[fold],"Decision tallies mismatch")
        if fold=="hold":
            require(job.clears(report[fold])==report["gate"],"Incorrect diagnostic gate")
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
