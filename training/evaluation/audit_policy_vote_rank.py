"""Check the sampling frame, exact votes, fit-only model and held arithmetic."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

from train_planning_v2 import save
import train_policy_vote_rank as job


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    m=r["meta"]
    assert sha256(Path(job.__file__).read_bytes()).hexdigest()==m["source_sha256"]
    assert sha256(Path("simulator.py").read_bytes()).hexdigest()==m["simulator_sha256"]
    def read(k):
        f=a.report.with_suffix(f".{k}.json.gz")
        assert sha256(f.read_bytes()).hexdigest()==r["hashes"][k]
        with gzip.open(f,"rt") as data:
            return json.load(data)
    fit=None
    tapes=set()
    tally={}
    for fold,offset in (("fit",0),("hold",m["shift"])):
        census=read(fold+".census")
        s=m["seed"]+offset
        assert [(z["seed"],z["order"],z["seat"],z["strict"]) for z in census]==[
            (s+i,i%6,seat,b) for i in range(m["boards"]) for b in (False,True) for seat in range(4)]
        for z in census:
            if (x:=z["position"]) is None:
                continue
            aa,bb=x["actions"]
            assert aa[0]!=bb[0]
            assert x["votes"]=={"both":[bb,bb],"predecessor":[bb,aa],"frozen":[aa,bb]}[x["tag"]]
        cnt,rows=job.schedule(census,fold)
        assert cnt==r["gate"][fold]
        if fold not in r["hashes"]:
            assert not rows or (fold=="hold" and fit is None)
            continue
        data=read(fold)
        assert len(data)==len(rows)
        total=0
        for entry,expected in zip(data,rows,strict=True):
            pos=entry["position"]
            assert {**entry,"position":{k:v for k,v in pos.items() if k not in ("tapes","rollouts")}}==expected
            assert len(pos["tapes"])==len(pos["rollouts"])==m["tapes"][fold]
            assert len(set(pos["tapes"]))==m["tapes"][fold] and not tapes.intersection(pos["tapes"])
            tapes.update(pos["tapes"])
            for pair in pos["rollouts"]:
                assert len(pair)==2 and all(w in (0,1) and t>=pos["turn"] for w,t in pair)
                total+=2
        tally[fold]=dict(menus=len(data),branches=total)
        if fold=="fit":
            fit=job.train(data)
            f=a.report.with_suffix(".model.json")
            assert sha256(f.read_bytes()).hexdigest()==r["model_sha256"]
            assert json.loads(f.read_text())==fit
        else:
            fresh=job.metrics(data,fit)
            assert fresh==r["hold"] and job.passes(fresh)==r["diagnostic_pass"]
    save(a.output,dict(ok=True,board_disjoint=True,hashes=r["hashes"],tally=tally))


if __name__=="__main__":
    main()
