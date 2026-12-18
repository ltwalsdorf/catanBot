"""Rebuild fit-only crossed heads and verify held matched trade futures."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import train_crossed_joint_menus as t
from train_planning_v2 import save


def audit(path):
    r=json.loads(path.read_bytes())
    m=r["meta"]
    for name,mod in (("source",t),("cross_source",t.cross),("joint_source",t.joint)):
        if sha256(Path(mod.__file__).read_bytes()).hexdigest()!=m[name+"_sha256"]:
            raise ValueError("Source pin differs")
    def get(k,z=True):
        suffix="."+k+".json"+(".gz" if z else "")
        return t.joint.common.read(path.with_suffix(suffix),r[k+"_sha256"],z)
    census=get("census")
    for fold,off in (("fit",0),("hold",2000)):
        expected=Counter((m["seed"]+off+i,i%6,s,b) for i in range(m["boards"])
                         for s in range(4) for b in (False,True))
        if expected!=Counter(tuple(x[k] for k in ("seed","order","seat","strict")) for x in census[fold]):
            raise ValueError("Incorrect fold/seat/order balance")
    support,plan=t.schedule(census)
    if support!=r["support"] or plan!=get("plan"):
        raise ValueError("Planned menus differ")
    out=dict(board_disjoint=True,fit_menus=0,hold_menus=0,terminal_branches=0)
    if not plan:
        if r["diagnostic_pass"] or "fit_sha256" in r:
            raise ValueError("Unsupported label collection")
        return out
    data={}
    seen=set()
    for fold,n in t.TAPES.items():
        data[fold]=get(fold)
        out[fold+"_menus"]=len(data[fold])
        for row,before in zip(data[fold],plan[fold],strict=True):
            p=row["position"]
            if ({**row,"position":{k:v for k,v in p.items() if k not in ("tapes","tails")}}!=before
                or [a[0] for a in p["actions"]]!=row["kinds"] or tuple(row["kinds"]) not in t.joint.TRIPLES
                or p["tapes"]!=t.joint.prev.keys(before,n) or seen.intersection(p["tapes"])
                or tuple(p["tails"])!=t.TAILS):
                raise ValueError("Invalid menu or tapes")
            seen.update(p["tapes"])
            for tail,tapes in p["tails"].items():
                if (len(tapes)!=n or any(len(triple)!=3 or any(w not in (0,1) or end<p["turn"]
                                             or veto<0 or (tail=="ordinary" and veto)
                                             for w,end,veto in triple) for triple in tapes)):
                    raise ValueError("Invalid terminal or trade veto counts")
    heads=get("model",False)
    if heads!=t.fit(data["fit"]):
        raise ValueError("Fit-only heads not reproduced")
    stats=t.metrics(data["hold"],heads)
    if stats!=r["hold"] or t.passes(stats)!=r["diagnostic_pass"]:
        raise ValueError("Held audit mismatch")
    out["terminal_branches"]=6*len(seen)
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    save(a.output,audit(a.report))


if __name__=="__main__":
    main()
