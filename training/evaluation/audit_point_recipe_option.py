"""Verify coverage, nominal probability contrast, and exact replay samples."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import train_point_recipe_option as job


def audit(p):
    raw=p.read_bytes()
    d=json.loads(raw)
    rows={}
    for k,h in d["files"].items():
        b=p.with_suffix(f".{k}.json.gz").read_bytes()
        assert sha256(b).hexdigest()==h
        rows[k]=json.loads(decompress(b))
    c,labels=rows["census"],rows["labels"]
    assert [tuple(r[k] for k in job.KEYS) for r in c]==job.jobs()
    assert job.selection(c)==[r["row"] for r in labels]
    assert d["diagnostic"]==job.metrics(labels,c)
    init,pins=job.framework.setup()
    assert d["pins"]==pins
    assert d["job"]==sha256(Path(job.__file__).read_bytes()).hexdigest()
    job.core.core.init(*init)
    reps={}
    observed=set()
    for x in labels:
        r=x["row"]
        p0=r["position"]
        a,b,z=p0["arms"]
        assert len({(m["move"][0],tuple(m["move"][1])) for m in (a,b,z)})==3
        assert z["projected"][2]>b["projected"][2]
        for arm in (a,b,z):
            ci,se,union,inter=arm["projected"]
            assert union==ci+se-inter and 0<=union<=36**4
        ids=[r["seed"]*4096+r["seat"]*128+int(r["strict"])*64+i for i in range(job.TAPES)]
        assert x["tapes"]==ids and observed.isdisjoint(ids)
        observed.update(ids)
        assert len(x["outcomes"])==len(ids)
        assert all(len(g)==3 and all(q[0] in (0,1) and q[4] in (0,1) for q in g) for g in x["outcomes"])
        reps.setdefault(r["strict"],x)
    for r in reps.values():
        assert job.label(r["row"])==r
    for strict in (False,True):
        r=next(r for r in c if r["strict"]==strict and not r["position"])
        assert job.census(tuple(r[k] for k in job.KEYS))==r
    return dict(passed=True,report_sha256=sha256(raw).hexdigest(),sources=len(c),
                replays=len(reps),tapes=len(observed))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=audit(a.report)
    job.save(a.output,result)
    print(result)
