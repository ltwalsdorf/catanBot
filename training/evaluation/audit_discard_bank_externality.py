"""Rebuild coverage, check board/tape isolation, and replay paired legal forks."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
from pathlib import Path

import train_discard_bank_externality as lab


def audit(path):
    report=json.loads(path.read_bytes())
    d=Path("docs")
    cat={row["id"]:row for row in json.loads((d/"bots.json").read_bytes())}
    champion,graph=[(d/cat[k]["path"]).read_bytes() for k in (lab.core.CONTROL,"graph-imitation")]
    for k,b in dict(champion=champion,graph=graph,simulator=Path("simulator.py").read_bytes(),
                    job=Path(lab.__file__).read_bytes()).items():
        assert sha256(b).hexdigest()==report["pins"][k]
    lab.core.core.init(str(d/"runtime"),json.loads(champion),graph)
    seen=set()
    tapes=set()
    result={}
    for fold in ("fit","hold"):
        if fold+"_census" not in report["files"]:
            assert fold=="hold" and not report["gate"]
            break
        raw=path.with_suffix(f".{fold}-census.json.gz").read_bytes()
        h=sha256(raw).hexdigest()
        assert h==report["files"][fold+"_census"]
        rows=json.loads(gzip.decompress(raw))
        schedule=lab.schedule(fold)
        assert [tuple(r[k] for k in lab.KEYS) for r in rows]==schedule
        boards={r["seed"] for r in rows}
        assert not boards&seen
        seen.update(boards)
        assert lab.coverage(rows)==report["coverage"][fold]
        chosen=lab.select(rows,fold)
        ix=set()
        for b in (False,True):
            for edit in (False,True):
                i=next((i for i,r in enumerate(rows) if r["strict"]==b and bool(r["position"])==edit),None)
                if i is not None:
                    ix.add(i)
        for i in ix:
            assert lab.census(schedule[i])==rows[i]
        count=dict(census_replays=len(ix),distinct_boards=len(boards),selected=len(chosen),
                   eligible_games=sum(r["position"] is not None for r in rows))
        result[fold]=count
        if not chosen:
            assert fold+"_labels" not in report["files"] and not report["gate"]
            break
        raw=path.with_suffix(f".{fold}-labels.json.gz").read_bytes()
        assert sha256(raw).hexdigest()==report["files"][fold+"_labels"]
        labels=json.loads(gzip.decompress(raw))
        n=lab.TAPES[fold]
        for r,l in zip(chosen,labels,strict=True):
            p=l["position"]
            assert {**l,"position":{k:v for k,v in p.items() if k not in ("tapes","rollouts")}}==r
            assert p["actions"][0]!=p["actions"][1]
            for k,d in p["actions"]:
                assert k=="discard" and sum(d)==sum(p["hand"])//2
                assert all(0<=x<=y for x,y in zip(d,p["hand"],strict=True))
                hand=[x-y for x,y in zip(p["hand"],d,strict=True)]
                c=[lab.COSTS[name] for name in ("city","settlement","road","buy")]
                assert list(lab.gaps(hand,c))==p["gaps"]
            seat=l["seat"]
            assert all(y[seat]>=x[seat] for x,y in zip(p["payout_anchor"],p["payout_alt"],strict=True))
            assert len(set(p["tapes"]))==len(p["rollouts"])==n and not tapes.intersection(p["tapes"])
            tapes.update(p["tapes"])
            assert all(len(pair)==2 and all(w in (0,1) and t>=p["turn"] for w,t in pair)
                       for pair in p["rollouts"])
        replay=[]
        for b in (False,True):
            ids=[i for i,r in enumerate(labels) if r["strict"]==b]
            replay.extend([ids[0],ids[-1]])
        for i in replay:
            assert lab.label((chosen[i],n))==labels[i]
        if fold=="fit":
            raw=path.with_suffix(".model.json").read_bytes()
            assert sha256(raw).hexdigest()==report["files"]["model"]
            m=json.loads(raw)
            assert lab.fit(labels)==m
        assert lab.metrics(labels,m)==report[fold]
        if fold=="hold":
            assert lab.gate(report[fold])==report["gate"]
        count.update(label_replays=len(replay),paired_tapes=len(labels)*n)
    return result


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    lab.save(a.output,audit(a.input))
