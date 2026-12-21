"""Verify draft forecast panel, board split and actual terminal replays."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import train_snake_launch_portfolio as lab


def audit(p):
    raw=p.read_bytes()
    d=json.loads(raw)
    init,pins=lab.framework.setup()
    assert d["pins"]==pins and d["job"]==sha256(Path(lab.__file__).read_bytes()).hexdigest()
    w={}
    for k,h in d["files"].items():
        suffix=".model.json" if k=="model" else "."+k.replace("_","-")+".json.gz"
        b=p.with_suffix(suffix).read_bytes()
        assert sha256(b).hexdigest()==h
        w[k]=json.loads(b if k=="model" else decompress(b))
    lab.core.core.init(*init)
    seen,tapes=set(),set()
    n=0
    for fold in d["coverage"]:
        c=w[fold+"_census"]
        assert [tuple(r[k] for k in lab.KEYS) for r in c]==lab.keys(fold)
        band={r["seed"] for r in c}
        assert seen.isdisjoint(band)
        seen.update(band)
        assert d["coverage"][fold]=={str(int(s)):len({r["seed"] for r in c if r["strict"]==s and r["position"]})
                                     for s in (False,True)}
        rows=w.get(fold+"_labels",[])
        assert lab.select(c)==[r["row"] for r in rows]
        if not rows:
            for s in (False,True):
                r=next(r for r in c if r["strict"]==s and not r["position"])
                assert lab.census(tuple(r[k] for k in lab.KEYS))==r
            continue
        for z in rows:
            r=z["row"]
            p0=r["position"]
            assert p0["actions"][0]!=p0["actions"][1] and len(p0["interim"]) in (0,2,4,6)
            a,b=p0["values"]
            assert b[0]>=a[0]-.45 and b[1]>=a[1]+.035
            ids=[r["seed"]*4096+r["seat"]*128+int(r["strict"])*64+i for i in range(lab.TAPES)]
            assert z["tapes"]==ids and tapes.isdisjoint(ids)
            tapes.update(ids)
            assert all(len(u)==2 and all(q[0] in (0,1) and q[2] is not None for q in u)
                       for u in z["outcomes"])
        if fold=="fit":
            assert lab.fit(rows)==w["model"]
        assert lab.metrics(rows,w["model"])==d[fold]
        for s in (False,True):
            r=next(r for r in rows if r["row"]["strict"]==s)
            assert lab.label(r["row"])==r
            n+=1
    return dict(passed=True,report_sha256=sha256(raw).hexdigest(),boards=len(seen),tapes=len(tapes),replays=n)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=audit(a.report)
    lab.save(a.output,result)
    print(result)
