"""Audit matched defaults and successor overrides without refitting on hold."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import train_successor_response_rank as t
from train_planning_v2 import save


def audit(path):
    r=json.loads(path.read_bytes())
    m=r["meta"]
    if sha256(Path(t.__file__).read_bytes()).hexdigest()!=m["source_sha256"]:
        raise ValueError("Incorrect training source")
    for f,k in ((t.JOINT_PATH,"joint"),(t.joint.prev.PRIOR_PATH,"pooled")):
        t.p.read(f,m[k+"_sha256"])
    def get(k,z=True):
        return t.p.read(path.with_suffix(f".{k}.json"+(".gz" if z else "")),r[k+"_sha256"],z)
    census=get("census")
    for fold,off in (("fit",0),("hold",2000)):
        expected=Counter((m["seed"]+off+i,i%6,s,b) for i in range(m["boards"])
                          for s in range(4) for b in (False,True))
        if expected!=Counter(tuple(x[k] for k in ("seed","order","seat","strict")) for x in census[fold]):
            raise ValueError("Wrong board/order/seat rotation")
    support,base=t.joint.schedule(census)
    plan=get("plan")
    for fold,menus in plan.items():
        for a,b in zip(menus,base[fold],strict=True):
            if ({k:v for k,v in a.items() if k!="prefix_probe"}!=b or len(a["prefix_probe"])!=3
                or any(type(x) is not bool for x in a["prefix_probe"])):
                raise ValueError("Invalid response probe")
    if set(plan)!=set(base) or support!=r["support"] or (bool(plan) and t.ready(plan))!=r["opened_labels"]:
        raise ValueError("Coverage gate did not reproduce")
    out=dict(board_disjoint=True,fit_menus=0,hold_menus=0,terminal_branches=0,second_overrides=0)
    if not r["opened_labels"]:
        if r["diagnostic_pass"] or "hold_sha256" in r or "fit_sha256" in r:
            raise ValueError("Unsupported data opened")
        return out
    return audit_labels(r,plan,get,out)


def audit_labels(r,plan,get,out):
    seen=set()
    lab={}
    for fold,n in t.TAPES.items():
        lab[fold]=get(fold)
        out[fold+"_menus"]=len(lab[fold])
        for row,b in zip(lab[fold],plan[fold],strict=True):
            q=row["position"]
            if ({**row,"position":{k:v for k,v in q.items() if k not in ("tails","tapes","edited")}}!=b
               or seen.intersection(q["tapes"]) or q["tapes"]!=t.joint.prev.keys(b,n)
               or len(q["edited"])!=n or [len(q["tails"][k]) for k in t.ARMS]!=[n,n]):
                raise ValueError("Invalid labelled menu")
            seen.update(q["tapes"])
            for d,e,flags in zip(q["tails"]["default"],q["tails"]["response"],q["edited"],strict=True):
                if len(d)!=3 or len(e)!=3 or len(flags)!=3:
                    raise ValueError("Incomplete continuations")
                for a0,a1,edit in zip(d,e,flags,strict=True):
                    if type(edit) is not bool or (not edit and a0!=a1) or any(
                        w not in (0,1) or turn<q["turn"] for w,turn in (a0,a1)):
                        raise ValueError("Unmatched default/response continuation")
                    out["terminal_branches"]+=1+edit
                    out["second_overrides"]+=edit
    model=get("model",False)
    if model!=t.fit(lab["fit"]):
        raise ValueError("Frozen model differs")
    stats=t.stats(lab["hold"],model)
    if stats!=r["hold"] or t.passes(stats)!=r["diagnostic_pass"]:
        raise ValueError("Held metrics differ")
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    save(a.output,audit(a.report))


if __name__=="__main__":
    main()
