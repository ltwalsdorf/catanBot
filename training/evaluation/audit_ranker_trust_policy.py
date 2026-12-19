"""Replay data-domain and fit/hold accounting for the trust policy experiment."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

import train_ranker_trust_policy as job
from train_planning_v2 import save


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_bytes())
    assert sha256(Path(job.__file__).read_bytes()).hexdigest()==r["pins"]["job"]
    assert sha256(job.MODEL.read_bytes()).hexdigest()==r["pins"]["model"]
    assert sha256(Path("simulator.py").read_bytes()).hexdigest()==r["pins"]["simulator"]
    norm=lambda x:json.loads(json.dumps(x))
    summary={}
    def data(f):
        path=a.report.with_suffix(f".{f}.json.gz")
        assert sha256(path.read_bytes()).hexdigest()==r["hashes"][f]
        actual=json.loads(gzip.decompress(path.read_bytes()))
        expected=[]
        for b in (False,True):
            n=r["fit_boards"] if f=="fit" else r["hold_boards"][int(b)]
            base=r["seed"]+(r["hold_offset"] if f=="hold" else 0)
            for i in range(n):
                for seat in range(4):
                    common=(base+i,i%6,seat,b)
                    expected.append((*common,"none","anchor"))
                    if f=="fit":
                        expected.extend((*common,m,"ranker") for m in job.TRUST)
                    else:
                        expected.extend((*common,r["selected"],m) for m in ("ranker","control"))
        assert [tuple(q[k] for k in ("seed","order","seat","strict","mode","arm")) for q in actual]==expected
        assert all(q["winner"] in range(4) and q["win"]==(q["seat"]==q["winner"])
                   and sum(q["edits"].values())<=q["eligible"] and q["turn"]>0 for q in actual)
        summary[f]=len(actual)
        return actual
    fit=data("fit")
    outcomes={m:job.view(fit,m,("anchor","ranker")) for m in job.TRUST}
    assert norm(outcomes)==r["fit"]
    selected,objective=job.select(outcomes)
    assert selected==r["selected"] and objective==r["objective"]
    path=a.report.with_suffix(".model.json")
    assert sha256(path.read_bytes()).hexdigest()==r["selection_sha256"]
    assert json.loads(path.read_bytes())==dict(source_sha256=job.PIN,selected=selected,objective=objective)
    if selected is not None:
        held=job.view(data("hold"),selected,("anchor","ranker","control"))
        assert norm(held)==r["hold"] and job.ready(held)==r["passed"]
    else:
        assert "hold" not in r["hashes"] and not r["passed"]
    save(a.output,dict(ok=True,board_disjoint=True,summary=summary,hashes=r["hashes"]))


if __name__=="__main__":
    main()
