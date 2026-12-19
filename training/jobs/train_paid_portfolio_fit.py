"""Fit-only continuation of Ch417 after its wait-menu support gate failed."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path

import train_roll_portfolio_shortlist as lab

CAP=24
TAPES=6


def select(rows):
    out=[]
    for strict in (False,True):
        used=set()
        counts=Counter()
        pool=[r for r in rows if r["strict"]==strict and "build" in r["menus"]]
        for _ in range(CAP):
            r=min((r for r in pool if r["seed"] not in used),
                  key=lambda r:(counts["seat",r["seat"]]+counts["order",r["order"]],
                  sha256(f'paid/{r["seed"]}/{r["seat"]}'.encode()).digest()))
            counts.update([("seat",r["seat"]),("order",r["order"])])
            used.add(r["seed"])
            out.append({**{k:r[k] for k in lab.KEYS},"bucket":"build","position":r["menus"]["build"]})
    return out


def run(path,workers):
    spec=json.loads(path.read_bytes())
    assert not spec["gate"] and set(spec["files"])=={"fit_census"}
    raw=path.with_suffix(".fit-census.json.gz").read_bytes()
    digest=sha256(raw).hexdigest()
    assert digest==spec["files"]["fit_census"]
    chosen=select(json.loads(gzip.decompress(raw)))
    root=Path("docs")
    cat={x["id"]:x for x in json.loads((root/"bots.json").read_bytes())}
    config,graph=[(root/cat[k]["path"]).read_bytes() for k in (lab.core.CONTROL,"graph-imitation")]
    for k,v in dict(champion=config,graph=graph,simulator=Path("simulator.py").read_bytes(),
                   job=Path(lab.__file__).read_bytes()).items():
        assert sha256(v).hexdigest()==spec["pins"][k]
    with ProcessPoolExecutor(workers,initializer=lab.core.core.init,
                             initargs=(str(root/"runtime"),json.loads(config),graph)) as pool:
        rows=list(pool.map(lab.label,((r,TAPES) for r in chosen)))
    labels=lab.core.write_raw(path.with_suffix(".paid-fit-labels.json.gz"),rows)
    m=lab.fit_heads(rows)
    model=path.with_suffix(".paid-fit-model.json")
    lab.save(model,m)
    report=dict(scope="paid fit only; no held outcomes, no release",source=digest,labels=labels,
                model=sha256(model.read_bytes()).hexdigest(),fit=lab.metrics(rows,m),
                positions=len(rows),tapes=TAPES,unused_hold_base=lab.SEED+2000,
                fit_job=sha256(Path(__file__).read_bytes()).hexdigest())
    assert all(v["fit_positions"]==2*len(rows) for v in m.values())
    lab.save(path.with_suffix(".paid-fit-report.json"),report)
    print(report,flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    run(a.input,a.workers)
