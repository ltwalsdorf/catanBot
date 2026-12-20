"""Audit the equal-budget deck teacher, held tapes and exact paired replays."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import train_stratified_deck_buy_rank as lab


def audit(p):
    raw=p.read_bytes()
    d=json.loads(raw)
    init,pins=lab.base.framework.setup()
    assert d["pins"]==pins and d["job"]==sha256(Path(lab.__file__).read_bytes()).hexdigest()
    data={}
    for k,h in d["files"].items():
        suffix=".model.json" if k=="model" else "."+k.replace("_","-")+".json.gz"
        b=p.with_suffix(suffix).read_bytes()
        assert sha256(b).hexdigest()==h
        data[k]=json.loads(b if k=="model" else decompress(b))
    lab.base.core.core.init(*init)
    boards,tapes=set(),set()
    replays=0
    for fold in d["coverage"]:
        c=data[fold+"_census"]
        assert [tuple(r[k] for k in lab.KEYS) for r in c]==lab.keys(fold)
        ids={r["seed"] for r in c}
        assert ids.isdisjoint(boards)
        boards.update(ids)
        assert d["coverage"][fold]=={str(int(s)):len({r["seed"] for r in c if r["strict"]==s and r["position"]})
                                     for s in (False,True)}
        rows=data.get(fold+"_labels",[])
        assert lab.select(c)==[z["row"] for z in rows]
        if not rows:
            for s in (False,True):
                r=next(r for r in c if r["strict"]==s and not r["position"])
                assert lab.census(tuple(r[k] for k in lab.KEYS))==r
            continue
        for x in rows:
            r=x["row"]
            pre=8192*r["seed"]+256*r["seat"]+128*int(r["strict"])
            iid=x["iid"]
            weights=x["strata"]
            assert [z[0] for z in iid]==[pre+i for i in range(len(iid))]
            if fold=="fit":
                assert len(iid)==len(weights)
                assert len({k for k,_,_ in weights})==len(iid)
                assert all(w>0 and z[0]==pre+64+i and k==z[1] for i,(k,w,z) in enumerate(weights))
            else:
                assert len(iid)==10 and not weights
            for z in iid+[r[2] for r in weights]:
                assert z[0] not in tapes and z[2][0] in (0,1) and z[3][0] in (0,1)
                tapes.add(z[0])
        if fold=="fit":
            assert lab.fit(rows)==data["model"]
        assert lab.metrics(rows,data["model"])==d[fold]
        for s in (False,True):
            z=next(z for z in rows if z["row"]["strict"]==s)
            assert json.loads(json.dumps(lab.label((fold,z["row"]))))==z
            replays+=1
    return dict(passed=True,report_sha256=sha256(raw).hexdigest(),source_boards=len(boards),
                tape_count=len(tapes),replayed_menus=replays)


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--report",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    r=audit(a.report)
    lab.save(a.output,r)
    print(r)
