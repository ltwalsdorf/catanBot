"""Verify independent forecasts, prospective selection and paired outcomes."""
from pathlib import Path
from hashlib import sha256
import gzip
import json
import sys
from train_planning_v2 import save
import test_joint_opening_port_portfolio as job


def read(path,digest):
    b=path.read_bytes()
    assert sha256(b).hexdigest()==digest
    return json.loads(gzip.decompress(b))


def audit(path):
    report=json.loads(path.read_bytes())
    rows=read(path.with_suffix(".census.json.gz"),report["census_sha256"])
    for r,t in zip(rows,((job.SEED+i,i%6,s) for i in range(job.BOARDS) for s in range(4)),strict=True):
        assert tuple(r[k] for k in ("seed","order","seat"))==t
        assert r["picks"]==job.choices(r["arms"],r["seat"])
        assert all(a["joint"]<=a["geometry"]+1e-12 and a["votes"] in (0,1,2,3) for a in r["arms"])
    picks=job.select(rows)
    assert len(picks)==report["sample"]
    n=0
    if picks:
        data=read(path.with_suffix(".terminal.json.gz"),report["terminal_sha256"])
        keys=set()
        for r,(q,t) in zip(data,((q,t) for q in picks for t in (False,True)),strict=True):
            assert all(r[k]==q[k] for k in ("seed","order","seat")) and r["strict"]==t
            assert r["ids"]==sorted({0,*q["picks"].values()})
            assert len(r["ids"])==len(r["actual"])
            assert len(r["keys"])==len(r["labels"])==job.TAPES
            for k,a in zip(r["keys"],r["labels"],strict=True):
                assert k not in keys and len(a)==len(r["ids"])
                keys.add(k)
                for i,(w,p,finish) in zip(r["ids"],a,strict=True):
                    assert w in (0,1) and (p is None or (q["arms"][i]["targets"] and 0<=p<=min(finish,24)))
                    n+=1
        assert json.loads(json.dumps(job.summarize(data,picks)))==report["results"]
    return dict(verified=True,setup_menus=len(rows),sample=len(picks),continuations=n)


if __name__=="__main__":
    p=Path(sys.argv[1])
    a=audit(p)
    save(p.with_name("audit.json"),a)
    print(a)
