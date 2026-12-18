"""Audit the competing-risk labels and frozen buy-versus-spend rankers."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

from collect_public_afterstate_menus import family,stable
import train_late_purchase_race as t
from train_planning_v2 import save


def check(ok,message):
    if not ok:
        raise ValueError(message)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    d={}
    for k,h in r["hashes"].items():
        b=a.report.with_suffix(".model.json" if k=="model" else f".{k}.json.gz").read_bytes()
        check(sha256(b).hexdigest()==h,"Digest mismatch")
        d[k]=json.loads(b if k=="model" else decompress(b))
    seed=r["meta"]["seed"]
    jobs={k:[(seed+o+i,i%6,s,u) for i in range(36) for s in range(4) for u in (False,True)]
          for k,o in (("fit",0),("hold",2000))}
    check(stable(jobs)==r["meta"]["plan"],"Changed plan")
    for k,items in jobs.items():
        check([tuple(z["job"]) for z in d["census"][k]]==items,"Wrong board rotations")
        check(t.plan(d["census"][k],t.CAP[k])==d["plan"][k],"Changed selection")
        check({s:len(v) for s,v in d["plan"][k].items()}==r["counts"][k],"Support mismatch")
    keys=set()
    total=0
    model_disagreements=None
    if r["supported"]:
        models={k:t.fit(d["fit"],v["penalty"]) for k,v in d["model"].items()}
        check(models==d["model"],"Fit-only reconstruction failed")
        for k in jobs:
            selected=[z for g in d["plan"][k].values() for z in g]
            for row,z in zip(selected,d[k],strict=True):
                m=z["menu"]
                check(row==z["row"] and stable(m)==row["digest"],"Menu mismatch")
                check(m["buy"][0]=="buy" and family(m["other"][0])==m["group"]==row["group"]
                      and len(m["x"])==len(t.FEATURES),"Bad purchase contrast")
                check(len(z["keys"])==t.TAPES,"Wrong tape count")
                for i,(key,out) in enumerate(zip(z["keys"],z["outcomes"],strict=True)):
                    check(key==int(stable("purchase-competing-risk-v1",row["job"],row["step"],i)[:15],16)
                          and key not in keys and len(out)==2,"Invalid or repeated tape")
                    keys.add(key)
                    for x in out:
                        y=x["early"]
                        check(x["win"] in (0,1) and x["turn"]>=m["turn"] and
                              (y=="next_focal_turn" or (x["win"] and y=="focal_finish")
                               or (not x["win"] and y=="rival_finish")),"Invalid competing-risk outcome")
                        check(y!="next_focal_turn" or x["turn"]>=m["turn"]+4,"Focal roll time inconsistent")
                        total+=1
        check(t.metrics(d["hold"],models)==r["held"],"Held stats mismatch")
        model_disagreements=sum(t.select(z["menu"],models["terminal"])!=t.select(z["menu"],models["race"])
                                for z in d["hold"])
    else:
        check(set(d)=={"census","plan"} and not r["held"]["regimes"],"Opened unsupported labels")
    check(total==r["branches"],"Branch count")
    save(a.output,dict(verified=True,branches=total,paired_futures=len(keys),model_disagreements=model_disagreements,held=r["held"]))


if __name__=="__main__":
    main()
