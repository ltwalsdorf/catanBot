"""Independently replay representative point-menu sources and verify archive decisions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path

import train_point_triads as job


def audit(path):
    meta=json.loads(path.read_bytes())
    init,pins=job.setup()
    if meta["pins"]!=pins:
        raise ValueError("Job, simulator, or incumbent pin changed")
    seen=set()
    tapes=set()
    data={}
    for name,digest in meta["files"].items():
        p=path.with_suffix(".model.json" if name=="model" else f".{name}.json.gz")
        b=p.read_bytes()
        if sha256(b).hexdigest()!=digest:
            raise ValueError("Archive digest mismatch")
        data[name]=json.loads(b if name=="model" else gzip.decompress(b))
    fit=job.supported(job.coverage(data["fit-census"]),"fit")
    if fit!=meta["fit_supported"]:
        raise ValueError("Unexpected fit support")
    expected_src=[]
    expected_labels=[]
    for f in ("fit","hold"):
        rows=data.get(f+"-census")
        if rows is None:
            continue
        keys=[tuple(r[k] for k in job.fw.KEYS) for r in rows]
        if keys!=job.jobs(f) or seen.intersection({k[0] for k in keys}):
            raise ValueError("Incorrect or overlapping board folds")
        seen.update(k[0] for k in keys)
        if job.coverage(rows)!=meta["coverage"][f]:
            raise ValueError("Coverage reconstruction mismatch")
        for b in (False,True):
            richest=max((r for r in rows if r["strict"]==b),key=lambda r:len(r["menus"]))
            expected_src.append(richest)
        for r in rows:
            for bucket,p in r["menus"].items():
                kinds=[a[0] for a in p["actions"]]
                point,role=bucket.split("/")
                if set(kinds)&set(job.KINDS)!={point} or len(set(kinds))!=3 or "end" not in kinds:
                    raise ValueError("Wrong menu geometry")
                if (role=="natural")!=(kinds[0]==point) or not 4<=p["standing"]<=7:
                    raise ValueError("Wrong point role")
        labels=data.get(f+"-labels",[])
        if not labels:
            continue
        schedule=[dict(r,position={k:v for k,v in r["position"].items() if k not in ("tapes","outcomes")}) for r in labels]
        if schedule!=job.select(rows,f,fit):
            raise ValueError("Incorrect labels schedule")
        for r in labels:
            keys=job.choice.pairs.keys(r,job.TAPES[f])
            if r["position"]["tapes"]!=keys or tapes.intersection(keys):
                raise ValueError("Repeated or wrong tapes")
            tapes.update(keys)
        if job.choice.metrics(labels,data["model"])!=meta[f]:
            raise ValueError("Wrong pooled result")
        family={p:job.choice.metrics([r for r in labels if r["bucket"].startswith(p+"/")],data["model"]) for p in fit}
        if family!=meta[f+"_families"]:
            raise ValueError("Wrong stratum result")
        expected_labels.append((schedule[0],job.TAPES[f],labels[0]))
    if "model" in data and job.choice.fit(data["fit-labels"])!=data["model"]:
        raise ValueError("Model reconstruction changed")
    if meta["gate"]!=("hold" in meta and job.choice.gate(meta["hold"])):
        raise ValueError("Wrong advancement gate")
    with ProcessPoolExecutor(4,initializer=job.core.core.init,initargs=init) as pool:
        replay=list(pool.map(job.census,[tuple(r[k] for k in job.fw.KEYS) for r in expected_src]))
        if replay!=expected_src:
            raise ValueError("Natural census replay differs")
        if list(pool.map(job.label,[(r,n) for r,n,_ in expected_labels]))!=[r for _,_,r in expected_labels]:
            raise ValueError("Label replay differs")
    return dict(source_replays=len(expected_src),label_replays=len(expected_labels),tapes=len(tapes),
                disjoint=True,gate=meta["gate"])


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
