"""Audit the disjoint sampling, terminal branches, and prevalence estimates."""
from pathlib import Path
from hashlib import sha256
import gzip
import json
import sys

from train_maritime_contest_strata import CAP,FLOOR,TAPES,fit,groups,metrics,schedule


def audit(path):
    r=json.loads(path.read_text())
    job=Path("training/jobs/train_maritime_contest_strata.py")
    assert sha256(job.read_bytes()).hexdigest()==r["pins"]["job"]
    inputs={}
    for k,h in r["hashes"].items():
        raw=path.with_suffix(f".{k}.json.gz").read_bytes()
        assert sha256(raw).hexdigest()==h
        inputs[k]=json.loads(gzip.decompress(raw))
    if "fit" in inputs:
        raw=path.with_suffix(".model.json").read_bytes()
        m=json.loads(raw)
        assert sha256(raw).hexdigest()==r["model_sha256"] and fit(inputs["fit"])==m
    all_keys=[]
    for f,off in (("fit",0),("hold",2000)):
        census=inputs[f+".census"]
        expected={(r["seed"]+off+i,i%6,s,b) for i in range(r["boards"]) for s in range(4)
                  for b in (False,True)}
        observed={tuple(x[k] for k in ("seed","order","seat","strict")) for x in census}
        assert len(census)==len(expected) and observed==expected
        cells=groups(census)
        assert r["coverage"][f]=={f"{int(b)}:{t}":len(g) for (b,t),g in cells.items()}
        if f not in inputs:
            assert min(map(len,cells.values()))<FLOOR or "fit" not in inputs
            continue
        labels=inputs[f]
        assert [{k:v for k,v in x.items() if k not in ("keys","outcomes")} for x in labels]==schedule(cells,CAP[f])
        for x in labels:
            assert len(x["keys"])==len(x["outcomes"])==TAPES[f]
            for triple in x["outcomes"]:
                assert len(triple)==3 and triple[2][1]==1 and triple[2][2]==0
                assert all(w in (0,1) and p in (0,1) and q in (0,1) and p+q<=1 and
                           t>=x["position"]["turn"] for w,p,q,t in triple)
            all_keys.extend(x["keys"])
        assert metrics(labels,m,cells)==r[f]
    assert len(set(all_keys))==len(all_keys)
    print(len(all_keys)*3,"terminal branches; audit passed")


if __name__=="__main__":
    audit(Path(sys.argv[1]))
