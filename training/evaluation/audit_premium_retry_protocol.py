"""Audit paired match coverage, fit freeze, and edited-game accounting."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys

from train_premium_retry_protocol import assign,fit,metrics,shuffle_controls
from collections import Counter,defaultdict
from random import Random


def audit(path):
    report=json.loads(path.read_text())
    job=Path("training/jobs/train_premium_retry_protocol.py")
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
            assert (r["x"] is None or len(r["x"])==27) and len(r["outcomes"])==3
            trigger=r["trigger"]
            assert (r["x"] is None)==(trigger is None)
            if trigger is not None:
                assert trigger[0]>=0 and trigger[1]>0 and 0<=trigger[2]<4
                assert trigger[2]!=r["seat"] and sum(trigger[3])==sum(trigger[4])==1
            else:
                assert r["outcomes"].count(r["outcomes"][0])==3
            assert len(r["stats"])==3
            for j,((offers,premium,retries,rescues,net,closed),(_,e,_)) in enumerate(
                    zip(r["stats"],r["outcomes"],strict=True)):
                assert 0<=premium<=offers and 0<=rescues<=retries<=offers
                assert net==premium and 0<=closed<=offers+retries
                if j:
                    assert closed==premium+rescues and e==offers+retries
                else:
                    assert premium==retries==rescues==e==0
                if j!=2:
                    assert retries==0
            assert r["outcomes"][0][1]==0
            assert all(w in (0,1) and 0<=e and t>0 for w,e,t in r["outcomes"])
            assert all(v==r["outcomes"][0] for v in r["outcomes"] if v[1]==0)
        if group=="fit":
            assert fit(data)==model
        picks=assign(data,model)
        def histogram(arms):
            return Counter((r["strict"], r["seat"], r["order"], k)
                           for r,k in zip(data,arms,strict=True))
        expected_hist=histogram(picks)
        for control in shuffle_controls(data,picks):
            assert histogram(control)==expected_hist
            assert all(not k for r,k in zip(data,control,strict=True) if r["trigger"] is None)
        assert metrics(data,model)==report[group]
        if group=="hold":
            # Sample complete boards to keep seat rotations dependent.
            for strict in (False,True):
                by_board=defaultdict(int)
                for r,j in zip(data,picks,strict=True):
                    if r["strict"]==strict:
                        by_board[r["seed"]]+=r["outcomes"][j][0]-r["outcomes"][0][0]
                values=list(by_board.values())
                rng=Random(407)
                boot=sorted(100*sum(rng.choices(values,k=len(values)))/(4*len(values))
                            for _ in range(4096))
                print("strict" if strict else "ordinary",
                      "paired game-win difference, board bootstrap 95%:",boot[102],boot[3993])
        count+=len(data)*3
    print(count,"completed paired games; audit passed")


if __name__=="__main__":
    audit(Path(sys.argv[1]))
