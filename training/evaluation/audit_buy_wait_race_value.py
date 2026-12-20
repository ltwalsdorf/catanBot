"""Reconstruct metrics and representative public-race and terminal outcomes."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import train_buy_wait_race_value as lab


def audit(p):
    raw=p.read_bytes()
    d=json.loads(raw)
    init,pins=lab.framework.setup()
    assert d["pins"]==pins and d["job"]==sha256(Path(lab.__file__).read_bytes()).hexdigest()
    data={}
    for k,h in d["files"].items():
        suffix=".model.json" if k=="model" else "."+k.replace("_","-")+".json.gz"
        b=p.with_suffix(suffix).read_bytes()
        assert sha256(b).hexdigest()==h
        data[k]=json.loads(b if k=="model" else decompress(b))
    lab.core.core.init(*init)
    seen=set()
    tape=set()
    replays=0
    for fold in d["coverage"]:
        c=data[fold+"_census"]
        keys=[tuple(r[k] for k in lab.KEYS) for r in c]
        assert keys==lab.keys(fold)
        boards={k[0] for k in keys}
        assert boards.isdisjoint(seen)
        seen.update(boards)
        assert d["coverage"][fold]=={str(int(s)):len({r["seed"] for r in c if r["strict"]==s and r["position"]})
                                     for s in (False,True)}
        rows=data.get(fold+"_labels",[])
        assert lab.select(c)==[z["row"] for z in rows]
        if not rows:
            for s in (False,True):
                r=next(r for r in c if r["strict"]==s and r["position"] is None)
                assert lab.census(tuple(r[k] for k in lab.KEYS))==r
            continue
        for z in rows:
            r=z["row"]
            assert set(r["position"]["actions"])=={"buy","end"}
            ids=[r["seed"]*4096+r["seat"]*128+int(r["strict"])*64+i for i in range(lab.TAPES)]
            assert z["tapes"]==ids and tape.isdisjoint(ids)
            tape.update(ids)
            assert len(z["outcomes"])==len(ids) and all(len(t)==2 and all(len(a[2])==2 for a in t)
                                                        for t in z["outcomes"])
        if fold=="fit":
            assert lab.fit(rows)==data["model"]
        assert lab.measure(rows,data["model"])==d[fold]
        for s in (False,True):
            z=next(z for z in rows if z["row"]["strict"]==s)
            assert lab.label(z["row"])==z
            replays+=1
    return dict(passed=True,report_sha256=sha256(raw).hexdigest(),source_boards=len(seen),
                tapes=len(tape),replayed_menus=replays)


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--report",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    r=audit(a.report)
    lab.save(a.output,r)
    print(r)
