"""Reconstruct selection, compare fit and metrics, and independently replay sampled menus."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path

import train_choice_tape_rank as job


def audit(path):
    report=json.loads(path.read_bytes())
    init,pins=job.fw.setup()
    pins["choice_job"]=sha256(Path(job.__file__).read_bytes()).hexdigest()
    if pins!=report["pins"]:
        raise ValueError("Unexpected policy or code pins")
    data={}
    for name,digest in report["files"].items():
        target=path.with_suffix(".model.json" if name=="model" else f".{name}.json.gz")
        if sha256(target.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Wrong digest for {name}")
        data[name]=json.loads(target.read_bytes() if name=="model" else gzip.decompress(target.read_bytes()))
    fold_seeds={}
    tape_ids=set()
    trials=[]
    expected=[]
    for fold,off in (("fit",0),("hold",2000)):
        census=data.get(fold+"-census")
        if census is None:
            continue
        actual={tuple(r[k] for k in job.fw.KEYS) for r in census}
        planned={(job.SEED+off+i,i%6,s,b) for i in range(job.BOARDS) for s in range(4) for b in (False,True)}
        if actual!=planned or len(census)!=len(planned):
            raise ValueError("Unexpected source schedules")
        fold_seeds[fold]={r["seed"] for r in census}
        counts={str(int(s)):len({r["seed"] for r in census if r["strict"]==s and r["position"]}) for s in (False,True)}
        if counts!=report["coverage"][fold]:
            raise ValueError("Coverage differs")
        rows=data.get(fold+"-labels",[])
        plain=[dict(r,position={k:v for k,v in r["position"].items() if k not in ("tapes","outcomes")}) for r in rows]
        if plain!=job.select(census,fold):
            raise ValueError("Selection differs")
        for r in rows:
            p=r["position"]
            if len({a[0] for a in p["actions"]})!=3 or p["actions"][-1][0]!="end":
                raise ValueError("Incorrect choice menu")
            if p["tapes"]!=job.pairs.keys(r,job.TAPES[fold]) or any(t in tape_ids for t in p["tapes"]):
                raise ValueError("Repeated or incorrect chance tapes")
            tape_ids.update(p["tapes"])
        for strict in (False,True):
            ix=next((i for i,r in enumerate(rows) if r["strict"]==strict),None)
            if ix is not None:
                trials.append((plain[ix],job.TAPES[fold]))
                expected.append(rows[ix])
        if rows and job.metrics(rows,data["model"])!=report[fold]:
            raise ValueError("Metric mismatch")
    if fold_seeds.get("fit",set())&fold_seeds.get("hold",set()):
        raise ValueError("Overlapping board folds")
    if "model" in data and job.fit(data["fit-labels"])!=data["model"]:
        raise ValueError("Model fit mismatch")
    if ("hold" in report and job.gate(report["hold"]))!=report["gate"]:
        raise ValueError("Promotion gate mismatch")
    with ProcessPoolExecutor(4,initializer=job.core.core.init,initargs=init) as pool:
        if list(pool.map(job.label,trials))!=expected:
            raise ValueError("Exact replay mismatch")
    return dict(replayed=len(trials),tapes=len(tape_ids),disjoint=True,gate=report["gate"])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    out=audit(a.input)
    job.save(a.output,out)
    print(out)


if __name__=="__main__":
    main()
