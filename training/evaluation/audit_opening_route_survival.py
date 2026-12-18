"""Verify disjoint boards, target labels and frozen forecast metrics."""
from pathlib import Path
from hashlib import sha256
import gzip
import json
import sys

from train_planning_v2 import save
import fit_opening_route_survival as job


def audit(path):
    report=json.loads(path.read_bytes())
    model=json.loads(path.with_suffix(".model.json").read_bytes())
    targets=0
    for f,o in (("fit",0),("hold",2000)):
        blob=path.with_suffix(f".{f}.json.gz").read_bytes()
        assert sha256(blob).hexdigest()==report["hashes"][f]
        rows=json.loads(gzip.decompress(blob))
        plan=[(job.SEED+o+i,i%6,s) for i in range(job.BOARDS) for s in range(4)]
        for r,t in zip(rows,plan,strict=True):
            assert tuple(r[k] for k in ("seed","order","seat"))==t
            assert len({z["site"] for z in r["targets"]})==len(r["targets"])
            for z in r["targets"]:
                assert z["distance"] in (1,2) and 0<=z["x"][-1]<=1
                assert all(z[k] in (0,1) for k in ("port","rival","own_only","roads"))
                assert not (z["rival"] and z["own_only"])
                if r["seat"]==3:
                    assert z["rival"]==z["roads"]==z["x"][-1]==0
                targets+=1
        if f=="fit":
            assert {k:job.fit(rows,n) for k,n in (("geometry",5),("proximity",6),("shadow",7))}==model
        assert json.loads(json.dumps(job.evaluate(rows,model)))==report["results"][f]
    return dict(verified=True,targets=targets,board_disjoint=True,fit_reproduced=True)


if __name__=="__main__":
    p=Path(sys.argv[1])
    a=audit(p)
    save(p.with_name("audit.json"),a)
    print(a)
