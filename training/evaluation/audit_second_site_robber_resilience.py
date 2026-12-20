"""Audit setup proposals, partition, model, and exact chance continuations."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path

import train_second_site_robber_resilience as job


def classify(keys):
    """Decompose coverage failures before generating any outcome labels."""
    s=job.core.source(*keys)
    for _ in range(17):
        b,v=s.decision()
        before=job.locked(b)
        a=b.choose(v)
        if v.seat==keys[2] and v.phase=="setup_settlement" and v.buildings.count((v.seat,1))==1:
            if before or job.locked(b):
                return "protected"
            first=next(i for i,z in enumerate(v.buildings) if z==(v.seat,1))
            q=sorted(v.actions,key=lambda m:(-b.score(v,m),m.args))[:10]
            if a not in q:
                q[-1]=a
            f={m:job.funding(v.board,first,m.args[0],v.hand) for m in q}
            n=min(q,key=lambda m:(f[m][0],-b.score(v,m),m.args))
            w=min(q,key=lambda m:(f[m][1],f[m][0],-b.score(v,m),m.args))
            if a==n==w:
                return "all_same"
            if n==w:
                return "nominal_robust_same"
            if a==n:
                return "natural_nominal_same"
            if a==w:
                return "natural_robust_same"
            if f[n][0]>=f[a][0]-.015 or f[w][1]>=f[n][1]-.015:
                return "distinct_but_small"
            return "qualified"
        s.advance(a)
    raise ValueError("Second settlement absent")


def audit(path):
    report=json.loads(path.read_bytes())
    init,pins=job.setup()
    if pins!=report["pins"]:
        raise ValueError("Frozen code or policies differ")
    data={}
    for name,expected in report["files"].items():
        raw=path.with_suffix(".model.json" if name=="model" else f".{name}.json.gz").read_bytes()
        if sha256(raw).hexdigest()!=expected:
            raise ValueError("Archive digest mismatch")
        data[name]=json.loads(raw if name=="model" else gzip.decompress(raw))
    board_ids=set()
    tape_ids=set()
    work,expected=[],[]
    samples=[]
    for fold in ("fit","hold"):
        rows=data.get(fold+"-census",[])
        if not rows:
            continue
        keys=[tuple(r[k] for k in job.base.fw.KEYS) for r in rows]
        new={r["seed"] for r in rows}
        if keys!=job.jobs(fold) or new&board_ids or job.coverage(rows)!=report["coverage"][fold]:
            raise ValueError("Coverage or board schedule changed")
        board_ids.update(new)
        for strict in (False,True):
            r=next((r for r in rows if r["strict"]==strict and r["position"]),None)
            if r is not None:
                samples.append(r)
        labels=data.get(fold+"-labels",[])
        plain=[dict(r,position={k:v for k,v in r["position"].items() if k not in ("tapes","outcomes")}) for r in labels]
        if plain!=job.select(rows,fold):
            raise ValueError("Independent board selection differs")
        for r in labels:
            p=r["position"]
            sites=[q[0] for k,q in p["actions"] if k=="settlement"]
            if (len(set(sites))!=3 or p["first"] in sites or p["nominal"][1]>=p["nominal"][0]-.015
                or p["worst"][2]>=p["worst"][1]-.015):
                raise ValueError("Not three distinct meaningful proposals")
            q=job.base.pairs.keys(r,job.TAPES[fold])
            if q!=p["tapes"] or tape_ids.intersection(q) or len(p["outcomes"])!=len(q):
                raise ValueError("Chance schedule differs")
            tape_ids.update(q)
        if labels:
            for strict in (False,True):
                i=next(i for i,r in enumerate(labels) if r["strict"]==strict)
                work.append((plain[i],job.TAPES[fold]))
                expected.append(labels[i])
            if job.metrics(labels,data["model"])!=report[fold]:
                raise ValueError("Reported result differs")
    if "model" in data and dict(plain=job.fit(data["fit-labels"],False),full=job.fit(data["fit-labels"],True))!=data["model"]:
        raise ValueError("Frozen fit differs")
    if ("hold" in report and job.gate(report["hold"]))!=report["gate"]:
        raise ValueError("Gate differs")
    with ProcessPoolExecutor(4,initializer=job.core.core.init,initargs=init) as pool:
        if list(pool.map(job.census,[tuple(r[k] for k in job.base.fw.KEYS) for r in samples]))!=samples:
            raise ValueError("Natural source replay differs")
        if list(pool.map(job.label,work))!=expected:
            raise ValueError("Chance continuation replay differs")
        bank=data["fit-census"]
        assignments=list(pool.map(classify,[tuple(r[k] for k in job.base.fw.KEYS) for r in bank],chunksize=4))
    if any((why=="qualified")!=bool(r["position"]) for why,r in zip(assignments,bank,strict=True)):
        raise ValueError("Coverage decomposition disagrees")
    breakdown={str(int(s)):dict(Counter(why for why,r in zip(assignments,bank,strict=True) if r["strict"]==s))
               for s in (False,True)}
    return dict(census_replays=len(samples),label_replays=len(work),tapes=len(tape_ids),
                disjoint=True,gate=report["gate"],coverage_reasons=breakdown)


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
