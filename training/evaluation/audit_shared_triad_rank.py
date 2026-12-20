"""Verify fit provenance, balanced menus, and holdout replay for shared triads."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path

import train_shared_triad_rank as job


def audit(path):
    report=json.loads(path.read_bytes())
    init,pins,bank=job.setup()
    if pins!=report["pins"] or {str(k):v for k,v in job.PINS.items()}!=report["training_pins"]:
        raise ValueError("Immutable training provenance differs")
    data={}
    for name,expected in report["files"].items():
        b=path.with_suffix(".model.json" if name=="model" else f".{name}.json.gz").read_bytes()
        if sha256(b).hexdigest()!=expected:
            raise ValueError("Archive digest mismatch")
        data[name]=json.loads(b if name=="model" else gzip.decompress(b))
    if job.fit(bank)!=data["model"]:
        raise ValueError("Frozen fit reconstruction differs")
    fit_tapes={t for group in bank.values() for r in group for t in r["position"]["tapes"]}
    fit_boards={r["seed"] for group in bank.values() for r in group}
    census=data["hold-census"]
    if ([tuple(r[k] for k in job.base.fw.KEYS) for r in census]!=job.jobs()
        or fit_boards&{r["seed"] for r in census} or job.coverage(census)!=report["coverage"]):
        raise ValueError("Incorrect or overlapping held boards")
    plan=job.select(census)
    labels=data.get("hold-labels",[])
    plain=[dict(r,position={k:v for k,v in r["position"].items() if k not in ("tapes","outcomes")}) for r in labels]
    if plain!=plan:
        raise ValueError("Held menu selection mismatch")
    used=set(fit_tapes)
    for r in labels:
        p=r["position"]
        arms=[a[0] for a in p["actions"]]
        if (len(set(arms))!=3 or arms[-1]!="end" or (arms[0] in job.point.KINDS)!=(r["domain"]=="point")
            or arms[1] in job.point.KINDS):
            raise ValueError("Wrong action identity")
        tapes=job.base.pairs.keys(r,job.TAPES)
        if tapes!=p["tapes"] or len(p["outcomes"])!=len(tapes) or used.intersection(tapes):
            raise ValueError("Chance tape mismatch")
        used.update(tapes)
    if labels and job.metrics(labels,data["model"])!=report["hold"]:
        raise ValueError("Held scores differ")
    if ("hold" in report and job.gate(report["hold"]))!=report["gate"]:
        raise ValueError("Gate differs")
    idx=[next(i for i,r in enumerate(labels) if r["strict"]==s and r["domain"]==d)
         for s in (False,True) for d in job.DOMAINS] if labels else []
    with ProcessPoolExecutor(4,initializer=job.core.core.init,initargs=init) as pool:
        if list(pool.map(job.label,[plain[i] for i in idx]))!=[labels[i] for i in idx]:
            raise ValueError("Exact terminal replay mismatch")
    return dict(replayed=len(idx),tapes=len(used)-len(fit_tapes),protected=True,disjoint=True,gate=report["gate"])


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
