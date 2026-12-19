"""Audit paired match coverage, fit freeze, and edited-game accounting."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys

from train_opening_economy_router import fit,metrics


def audit(path):
    report=json.loads(path.read_text())
    job=Path("training/jobs/train_opening_economy_router.py")
    assert sha256(job.read_bytes()).hexdigest()==report["pins"]["job"]
    raw=path.with_suffix(".model.json").read_bytes()
    assert sha256(raw).hexdigest()==report["model_sha256"]
    model=json.loads(raw)
    count=0
    for group,off in (("fit",0),("hold",2000)):
        raw=path.with_suffix(f".{group}.json.gz").read_bytes()
        assert sha256(raw).hexdigest()==report["hashes"][group]
        data=json.loads(gzip.decompress(raw))
        expected={(report["seed"]+off+i,i%6,s,b) for i in range(report["boards"][group])
                  for s in range(4) for b in (False,True)}
        assert len(data)==len(expected)
        assert {tuple(x[k] for k in ("seed","order","seat","strict")) for x in data}==expected
        for r in data:
            assert len(r["x"])==11 and len(r["outcomes"])==3
            assert r["outcomes"][0][1]==0
            assert all(w in (0,1) and 0<=e<=7 and t>0 for w,e,t in r["outcomes"])
            assert all(v==r["outcomes"][0] for v in r["outcomes"] if v[1]==0)
        if group=="fit":
            assert fit(data)==model
        assert metrics(data,model)==report[group]
        count+=len(data)*3
    print(count,"completed paired games; audit passed")


if __name__=="__main__":
    audit(Path(sys.argv[1]))
