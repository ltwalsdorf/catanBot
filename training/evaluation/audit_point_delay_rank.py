"""Verify point-delay bank, split, fit, decisions, and exact chance replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path

import train_point_delay_rank as job


def inspect(path):
    report=json.loads(path.read_bytes())
    init,pins,fit,donor=job.setup()
    if pins!=report["pins"]:
        raise ValueError("Pinned inputs or policies changed")
    data={}
    for name,sha in report["files"].items():
        b=path.with_suffix(".model.json" if name=="model" else f".{name}.json.gz").read_bytes()
        if sha256(b).hexdigest()!=sha:
            raise ValueError("Archive hash differs")
        data[name]=json.loads(b if name=="model" else gzip.decompress(b))
    hold=data.get("hold-census",[])
    fseeds={r["seed"] for r in fit}
    hseeds={r["seed"] for r in hold}
    if fseeds & hseeds or (hold and [tuple(r[k] for k in job.point.fw.KEYS) for r in hold]!=job.jobs()):
        raise ValueError("Wrong or overlapping held board schedule")
    used=set()
    work,expected=[],[]
    for fold,bank in (("fit",fit),("hold",hold)):
        if bank and job.point.coverage(bank)!=report["coverage"][fold]:
            raise ValueError("Coverage mismatch")
        labels=data.get(fold+"-labels",[])
        if not labels:
            continue
        plan=[dict(r,position={k:v for k,v in r["position"].items() if k not in ("tapes","outcomes")}) for r in labels]
        if plan!=job.schedule(bank,fold):
            raise ValueError("Non-reproducible menu selection")
        for r in labels:
            p=r["position"]
            a,b,c=(x[0] for x in p["actions"])
            if r["bucket"]!=a+"/natural" or b in (*job.point.KINDS,"end") or c!="end":
                raise ValueError("Branch identity mismatch")
            q=job.choice.pairs.keys(r,job.TAPES[fold])
            if q!=p["tapes"] or used.intersection(q):
                raise ValueError("Unexpected or repeated branch tapes")
            used.update(q)
        for s in (False,True):
            i=next(i for i,r in enumerate(labels) if r["strict"]==s)
            work.append((plan[i],job.TAPES[fold]))
            expected.append(labels[i])
        if job.metrics(labels,data["model"],donor)!=report[fold]:
            raise ValueError("Reported outcomes differ")
    if "model" in data and job.choice.fit(data["fit-labels"])!=data["model"]:
        raise ValueError("Frozen fit differs")
    if ("hold" in report and job.gate(report["hold"]))!=report["gate"]:
        raise ValueError("Decision gate mismatch")
    with ProcessPoolExecutor(4,initializer=job.point.core.core.init,initargs=init) as pool:
        if list(pool.map(job.point.label,work))!=expected:
            raise ValueError("Exact replay differs")
    return dict(replayed=len(work),disjoint=True,tapes=len(used),gate=report["gate"])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    r=inspect(a.input)
    job.save(a.output,r)
    print(r)


if __name__=="__main__":
    main()
