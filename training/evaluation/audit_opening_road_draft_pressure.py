"""Verify exact source coverage, frozen matched heads and label totals."""
from hashlib import sha256
from pathlib import Path
import gzip
import json
import sys

from train_planning_v2 import save
import train_opening_road_draft_pressure as job


def audit(path):
    report=json.loads(path.read_bytes())
    model=json.loads(path.with_suffix(".model.json").read_bytes())
    tapes=set()
    branches=0
    for fold,offset in (("fit",0),("hold",2000)):
        b=path.with_suffix(f".{fold}.json.gz").read_bytes()
        assert sha256(b).hexdigest()==report["hashes"][fold]
        rows=json.loads(gzip.decompress(b))
        plan=[(job.SEED+offset+i,i%6,s,t) for i in range(job.BOARDS[fold]) for s in range(4) for t in (False,True)]
        for r,task in zip(rows,plan,strict=True):
            assert tuple(r[k] for k in ("seed","order","seat","strict"))==task
            assert all(len(a["x"])==len(report["features"]) for a in r["actions"])
            assert len({a["edge"] for a in r["actions"]})==len(r["actions"])
            if r["seat"]==3:
                assert all(a["x"][-4:]==[0,0,0,0] for a in r["actions"])
            picks=job.selects(r["actions"],model) if fold=="hold" else {}
            ids=sorted({0,*picks.values()}) if fold=="hold" else list(range(len(r["actions"])))
            assert r["picks"]==picks and r["ids"]==ids
            for i,(k,y) in enumerate(zip(r["keys"],r["y"],strict=True)):
                assert k==int(job.stable("opening-road-draft-pressure",task[0],task[2],task[3],i)[:15],16)
                assert k not in tapes
                tapes.add(k)
                assert len(y)==len(ids)
                for j,(win,port,finish) in zip(ids,y,strict=True):
                    assert win in (0,1) and (port is None or
                        (r["actions"][j]["targets"] and 0<=port<=min(finish,job.base.TURN_LIMIT)))
                    branches+=1
            assert len(r["keys"])==job.TAPES
        if fold=="fit":
            assert job.fit(rows)==model
        else:
            assert job.base.report(rows,model)==report["held"]
    assert branches==report["branches"]
    return dict(verified=True,futures=len(tapes),branches=branches,frozen_comparison=True)


if __name__=="__main__":
    p=Path(sys.argv[1])
    a=audit(p)
    save(p.with_name("audit.json"),a)
    print(a)
