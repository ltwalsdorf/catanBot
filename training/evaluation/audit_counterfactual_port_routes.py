"""Audit disjoint board design, matched route constraints and frozen picks."""
from pathlib import Path
from hashlib import sha256
import gzip
import json
import sys

from train_planning_v2 import save
import check_counterfactual_port_routes as job


def audit(path):
    report=json.loads(path.read_bytes())
    blob=path.with_suffix(".routes.json.gz").read_bytes()
    assert sha256(blob).hexdigest()==report["data_sha256"]
    rows=json.loads(gzip.decompress(blob))
    targets=0
    for r,p in zip(rows,((job.SEED+i,i%6,s) for i in range(job.BOARDS) for s in range(4)),strict=True):
        assert tuple(r[k] for k in ("seed","order","seat"))==p
        assert len({a["edge"] for a in r["arms"]})==len(r["arms"]) in (2,3)
        for a in r["arms"]:
            assert len({z["site"] for z in a["targets"]})==len(a["targets"])
            for z in a["targets"]:
                assert z["d"] in (1,2) and z["blocked"] in (0,1)
                assert all(0<=q<=1 for q in z["prob"].values())
                if r["seat"]==3:
                    assert z["blocked"]==0
                targets+=1
        for k,v in r["picks"].items():
            assert v==(job.select(r["arms"],k) if r["seat"]!=3 else None)
    assert json.loads(json.dumps(job.summary(rows)))==report["summary"]
    return dict(verified=True,setup_menus=len(rows),targets=targets,frozen_picks=True)


if __name__=="__main__":
    p=Path(sys.argv[1])
    a=audit(p)
    save(p.with_name("audit.json"),a)
    print(a)
