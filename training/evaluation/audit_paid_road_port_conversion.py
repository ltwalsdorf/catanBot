"""Verify disjoint legal road comparison coverage and optional frozen labels."""
from pathlib import Path
from hashlib import sha256
import gzip,json,sys
from train_planning_v2 import save
import train_paid_road_port_conversion as job


def audit(path):
    report=json.loads(path.read_bytes())
    n=0
    for f,o in (("fit",0),("hold",2000)):
        def raw(k,s):
            b=path.with_suffix(s).read_bytes()
            assert sha256(b).hexdigest()==report["hashes"][k]
            return json.loads(gzip.decompress(b))
        data=raw(f+"_census",f".{f}.census.json.gz")
        plan=((job.SEED+o+i,i%6,j,t) for i in range(job.BOARDS) for j in range(4) for t in (False,True))
        for r,q in zip(data,plan,strict=True):
            assert tuple(r[k] for k in ("seed","order","seat","strict"))==q
            for m in r["menus"]:
                a,b=m["arms"]
                assert a["edge"]!=b["edge"] and a["site"]!=b["site"]
                assert abs(a["pips"]-b["pips"])<=2 and m["deficit"] in (0,1,2)
                assert bool(sum(a["rate"]))!=bool(sum(b["rate"]))
                n+=1
        selected,support=job.select(data)
        assert support==report["support"][f]
        if report["results"]:
            rows=raw(f,f".{f}.json.gz")
            m=json.loads(path.with_suffix(".model.json").read_bytes())
            assert [dict((k,r[k]) for k in ("seed","order","seat","strict","menu")) for r in rows]==selected
            if f=="fit":
                assert job.fit(rows)==m
            assert job.summary(rows,m)==report["results"][f]
    assert bool(report["results"])==all(z["boards"]>=job.FLOOR for y in report["support"].values() for z in y.values())
    return dict(verified=True,menus=n,terminal=bool(report["results"]))


if __name__=="__main__":
    p=Path(sys.argv[1]); a=audit(p);save(p.with_name("audit.json"),a);print(a)
