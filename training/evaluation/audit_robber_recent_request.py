"""Audit public request coverage, tape schedule, and exact replay samples."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path
import train_robber_recent_request as job


def audit(path):
    raw=path.read_bytes()
    r=json.loads(raw)
    data={}
    for k,h in r["files"].items():
        b=path.with_suffix(f".{k}.json.gz").read_bytes()
        assert sha256(b).hexdigest()==h
        data[k]=json.loads(decompress(b))
    census,labels=data["census"],data["labels"]
    assert [tuple(z[k] for k in job.KEYS) for z in census]==job.jobs()
    assert job.choose(census)==[z["row"] for z in labels]
    assert job.metrics(labels,census)==r["diagnostic"]
    init,pins=job.framework.setup()
    assert r["pins"]==pins and r["job"]==sha256(Path(job.__file__).read_bytes()).hexdigest()
    job.core.core.init(*init)
    tape_ids=set()
    reps={}
    for z in labels:
        row=z["row"]
        p=row["position"]
        aid=[row["seed"]*4096+row["seat"]*128+int(row["strict"])*64+i for i in range(job.TAPES)]
        assert z["tapes"]==aid and not tape_ids.intersection(aid) and len(z["outcomes"])==job.TAPES
        assert {a[1] for a in p["actions"]}=={p["victim"]} and p["actions"][0][0]!=p["actions"][1][0]
        assert all(len(pair)==2 and all(x[0] in (0,1) and x[3] in (None,0,1) for x in pair)
                   for pair in z["outcomes"])
        tape_ids.update(aid)
        reps.setdefault((row["strict"],p["resource"]),z)
    for z in reps.values():
        assert job.label(z["row"])==z
    for strict in (False,True):
        z=next(z for z in census if z["strict"]==strict and not z["position"])
        assert job.census(tuple(z[k] for k in job.KEYS))==z
    return dict(passed=True,sha256=sha256(raw).hexdigest(),sources=len(census),
                tapes=len(tape_ids),replayed_cells=len(reps))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--report",required=True,type=Path)
    ap.add_argument("--output",required=True,type=Path)
    a=ap.parse_args()
    r=audit(a.report)
    job.save(a.output,r)
    print(r)
