"""Verify fixed-menu records, sample coverage, paired data and fit-only model."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import train_competing_project_rank as job
from train_planning_v2 import save


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_bytes())
    assert sha256(Path(job.__file__).read_bytes()).hexdigest()==r["pins"]["job"]
    assert sha256(Path("simulator.py").read_bytes()).hexdigest()==r["pins"]["simulator"]
    def data(k):
        f=a.report.with_suffix(f".{k}.json.gz")
        assert sha256(f.read_bytes()).hexdigest()==r["hashes"][k]
        return json.loads(gzip.decompress(f.read_bytes()))
    keys=set()
    summary={}
    model=None
    for f,off in (("fit",0),("hold",2000)):
        census=data(f+".census")
        assert [(x["seed"],x["order"],x["seat"],x["strict"]) for x in census]==[
            (r["seed"]+off+i,i%6,s,b) for i in range(r["boards"]) for b in (False,True) for s in range(4)]
        for x in census:
            z=x["position"]
            if z:
                moves=[(m["move"][0],tuple(m["move"][1])) for m in z["actions"]]
                assert len(moves)==len(set(moves))==3
                assert [m[0] for m in z["targets"]]==["city","settlement"]
                gaps=[m["gaps"] for m in z["actions"]]
                assert any(a[0]<b[0] and a[1]>b[1] for a in gaps for b in gaps)
                assert len({len(m["x"]) for m in z["actions"]})==1
        cnt,rows=job.sampling.schedule(census,f)
        assert cnt==r["gate"][f]
        if f not in r["hashes"]:
            assert not rows or (f=="hold" and model is None)
            continue
        q=data(f)
        n=r["tapes"][f]
        assert len(q)==len(rows)
        for z,test in zip(q,rows,strict=True):
            pos=z["position"]
            assert {**z,"position":{k:v for k,v in pos.items() if k not in ("rollouts","keys")}}==test
            assert len(pos["keys"])==len(set(pos["keys"]))==len(pos["rollouts"])==n
            assert not keys.intersection(pos["keys"])
            keys.update(pos["keys"])
            assert all(len(triple)==len(pos["actions"]) and all(w in (0,1) and t>=pos["turn"] and g in (0,1,2) for w,t,g in triple) for triple in pos["rollouts"])
        if f=="fit":
            model=job.train(q)
            m=a.report.with_suffix(".model.json")
            assert sha256(m.read_bytes()).hexdigest()==r["model_sha256"]
            assert model==json.loads(m.read_bytes())
        else:
            out=job.stats(q,model)
            assert out==r["hold"] and job.ready(out)==r["passed"]
        summary[f]=dict(menus=len(q),continuations=sum(len(z["position"]["actions"])*n for z in q))
    save(a.output,dict(ok=True,board_disjoint=True,summary=summary,hashes=r["hashes"]))


if __name__=="__main__":
    main()
