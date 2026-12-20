"""Verify board disjointness, timing labels, refit, and sampled terminal replays."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import train_bank_payment_timing as job


def audit(p):
    raw=p.read_bytes()
    d=json.loads(raw)
    init,pins=job.framework.setup()
    assert d["pins"]==pins and d["job"]==sha256(Path(job.__file__).read_bytes()).hexdigest()
    data={}
    for k,h in d["files"].items():
        suffix=".model.json" if k=="model" else "."+k.replace("_","-")+".json.gz"
        b=p.with_suffix(suffix).read_bytes()
        assert sha256(b).hexdigest()==h
        data[k]=json.loads(b if k=="model" else decompress(b))
    job.core.core.init(*init)
    seen=set()
    tapes=set()
    replays=0
    for fold in d["coverage"]:
        c=data[fold+"_census"]
        assert [tuple(r[k] for k in job.KEYS) for r in c]==job.keys(fold)
        ids={r["seed"] for r in c}
        assert ids.isdisjoint(seen)
        seen.update(ids)
        assert d["coverage"][fold]=={str(int(b)):len({r["seed"] for r in c if r["strict"]==b and r["position"]})
                                     for b in (False,True)}
        selected=job.choose(c)
        labels=data.get(fold+"_labels",[])
        assert selected==[z["row"] for z in labels]
        if not selected:
            for strict in (False,True):
                r=next(r for r in c if r["strict"]==strict and r["position"] is None)
                assert job.census(tuple(r[k] for k in job.KEYS))==r
            continue
        for z in labels:
            r=z["row"]
            a,b=r["position"]["actions"]
            assert a[0]!=b[0] and a[1]==b[1]
            ids=[r["seed"]*4096+r["seat"]*128+int(r["strict"])*64+i for i in range(job.TAPES)]
            assert z["tapes"]==ids and tapes.isdisjoint(ids)
            tapes.update(ids)
            assert len(z["outcomes"])==job.TAPES and all(len(g)==2 for g in z["outcomes"])
        if fold=="fit":
            assert job.fit(labels)==data["model"]
        assert job.metrics(labels,data["model"])==d[fold]
        for strict in (False,True):
            x=next(z for z in labels if z["row"]["strict"]==strict)
            assert job.label(x["row"])==x
            replays+=1
    return dict(passed=True,sha256=sha256(raw).hexdigest(),boards=len(seen),tapes=len(tapes),replays=replays)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--report",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    r=audit(a.report)
    job.save(a.output,r)
    print(r)
