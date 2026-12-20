"""Verify matched branch identities and repeat representative access-label rollouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path

import train_first_point_access as job


def audit(path):
    report=json.loads(path.read_bytes())
    init,pins=job.setup()
    if pins!=report["pins"]:
        raise ValueError("Job or policy pin mismatch")
    data={}
    for name,sha in report["files"].items():
        b=path.with_suffix(".model.json" if name=="model" else f".{name}.json.gz").read_bytes()
        if sha256(b).hexdigest()!=sha:
            raise ValueError("Stored digest does not match")
        data[name]=json.loads(b if name=="model" else gzip.decompress(b))
    seen_boards=set()
    seen_tapes=set()
    tests,expected=[],[]
    for fold in ("fit","hold"):
        rows=data.get(fold+"-census",[])
        if not rows:
            continue
        keys=[tuple(r[k] for k in job.base.fw.KEYS) for r in rows]
        boards={k[0] for k in keys}
        if keys!=job.jobs(fold) or seen_boards&boards or job.coverage(rows)!=report["coverage"][fold]:
            raise ValueError("Wrong coverage or overlapping board folds")
        seen_boards.update(boards)
        selected=job.choose(rows,fold)
        labels=data.get(fold+"-labels",[])
        plain=[dict(r,position={k:v for k,v in r["position"].items() if k not in ("tapes","outcomes")}) for r in labels]
        if plain!=selected:
            raise ValueError("Selected choice menus differ")
        for r in labels:
            p=r["position"]
            tapes=job.base.pairs.keys(r,job.TAPES[fold])
            if len({a[0] for a in p["actions"]})!=3 or p["actions"][-1][0]!="end" or any(a[0] in job.POINT for a in p["actions"]):
                raise ValueError("Invalid unavailable-build menu")
            if tapes!=p["tapes"] or seen_tapes.intersection(tapes) or len(p["outcomes"])!=len(tapes):
                raise ValueError("Incorrect chance schedule")
            seen_tapes.update(tapes)
            for trip in p["outcomes"]:
                if len(trip)!=3:
                    raise ValueError("Missing branch")
                for _,turn,availability in trip:
                    if availability is not None and (not 0<=availability[0]<=min(job.HORIZON,turn-p["turn"])
                        or not availability[1] or not set(availability[1])<=set(job.POINT)):
                        raise ValueError("Access label outside fixed horizon")
        if not labels:
            continue
        for strict in (False,True):
            i=next(i for i,r in enumerate(labels) if r["strict"]==strict)
            tests.append((plain[i],job.TAPES[fold]))
            expected.append(labels[i])
        if job.metrics(labels,data["model"])!=report[fold]:
            raise ValueError("Held or fit metrics differ")
    if "model" in data and job.fit(data["fit-labels"])!=data["model"]:
        raise ValueError("Refit differs")
    if ("hold" in report and job.gate(report["hold"]))!=report["gate"]:
        raise ValueError("Gate differs")
    with ProcessPoolExecutor(4,initializer=job.core.core.init,initargs=init) as pool:
        if list(pool.map(job.label,tests))!=expected:
            raise ValueError("Exact replay differs")
    return dict(replayed=len(tests),tapes=len(seen_tapes),disjoint=True,gate=report["gate"])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    out=audit(a.input)
    job.save(a.output,out)
    print(out)


if __name__=="__main__":
    main()
