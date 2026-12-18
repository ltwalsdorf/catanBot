"""Audit exact strata and paired outcomes without fitting on held boards."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
from pathlib import Path
import json
from collections import Counter

from collect_public_afterstate_menus import stable
import train_dual_point_menu_rank as t
from train_planning_v2 import save


def require(ok,why):
    if not ok:
        raise ValueError(why)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--bridge",type=Path)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    data={}
    for k,h in r["hashes"].items():
        b=a.report.with_suffix(".model.json" if k=="model" else f".{k}.json.gz").read_bytes()
        require(sha256(b).hexdigest()==h,"Digest mismatch: "+k)
        data[k]=json.loads(b if k=="model" else decompress(b))
    seed=r["meta"]["seed"]
    jobs={k:[(seed+o+i,i%6,s,u) for i in range(36) for s in range(4) for u in (False,True)]
          for k,o in (("fit",0),("hold",2000))}
    require(stable(jobs)==r["meta"]["census_plan"],"Census plan")
    for k,js in jobs.items():
        rows=data["census"][k]
        require([tuple(z[x] for x in ("seed","order","seat","strict")) for z in rows]==js,"Census coverage")
        require(t.plan(rows)==data["plan"][k],"Selection changed")
        for key,count in r["realized"][k].items():
            require(count==sum(str(z["strict"])+":"+z["group"]==key for z in data["plan"][k]),"Coverage count")
    n=0
    tapes=set()
    if r["support"]:
        rebuilt={k:t.fit(data["fit"],v["context"]) for k,v in data["model"].items()}
        require(rebuilt==data["model"],"Weights not reproducible on fitting data")
        for k in jobs:
            for row,z in zip(data["plan"][k],data[k],strict=True):
                require(z["row"]==row and stable(z["menu"])==row["digest"],"Menu mismatch")
                actions=z["menu"]["actions"]
                kinds=[x["move"][0] for x in actions]
                require(len(set(kinds))==len(kinds) and all(len(x["x"])==len(t.FEATURES) for x in actions),
                        "Menu shape")
                if row["group"]=="dual":
                    require(set(t.POINT).issubset(kinds),"Dual menu missed a point build")
                if k=="hold":
                    expected=t.choices(z["menu"],rebuilt)
                    require(z["choices"]==expected and z["indices"]==sorted({0,*expected.values()}),"Hold picked with different models")
                else:
                    require(not z["choices"] and z["indices"]==list(range(len(actions))),"Fit menu pruned")
                require(len(z["keys"])==t.TAPES,"Tape count")
                for i,(key,out) in enumerate(zip(z["keys"],z["outcomes"],strict=True)):
                    require(key==int(stable("dual-point-v1",row["digest"],row["seed"],row["seat"],row["strict"],i)[:15],16)
                            and key not in tapes and len(out)==len(z["indices"]),"Tape and branch mismatch")
                    require(all(w in (0,1) and end>=z["menu"]["turn"] for w,end in out),"Invalid terminal label")
                    tapes.add(key)
                    n+=len(out)
        require(t.metrics(data["hold"],rebuilt)==r["held"],"Held aggregate mismatch")
    else:
        require(set(data)=={"plan","census"} and not r["held"],"Unsupported opened labels")
    require(r["branches"]==n,"Branch count")
    bridge=None
    if a.bridge:
        b=json.loads(a.bridge.read_text())
        require(b["meta"]["plan"]==r["hashes"]["plan"],"Bridge source mismatch")
        bd={}
        for k,h in b["hashes"].items():
            raw=a.bridge.with_suffix(".model.json" if k=="model" else f".{k}.json.gz").read_bytes()
            require(sha256(raw).hexdigest()==h,"Bad secondary digest")
            bd[k]=json.loads(raw if k=="model" else decompress(raw))
        rebuild={k:t.fit(bd["fit"],v["context"]) for k,v in bd["model"].items()}
        require(rebuild==bd["model"],"Bad bridge fit")
        nn=0
        cover={}
        for k,allplan in data["plan"].items():
            selected=[z for z in allplan if z["group"]=="bridge"]
            cover[k]=Counter()
            for row,z in zip(selected,bd[k],strict=True):
                require(row==z["row"] and stable(z["menu"])==row["digest"],"Secondary menu mismatch")
                menu=z["menu"]["actions"]
                anchor=menu[0]["move"][0]
                for opt in menu[1:]:
                    alt=opt["move"][0]
                    cover[k][anchor+">"+alt]+=1
                    if alt in ("road","bank"):
                        require(opt["x"][t.FEATURES.index("future_points")]>=1,"Not a paid point bridge")
                wanted={} if k=="fit" else t.choices(z["menu"],rebuild)
                ids=list(range(len(menu))) if k=="fit" else sorted({0,*wanted.values()})
                require(z["choices"]==wanted and z["indices"]==ids,"Secondary frozen policy mismatch")
                require(len(z["keys"])==t.TAPES,"Secondary tape count")
                for i,(key,ys) in enumerate(zip(z["keys"],z["outcomes"],strict=True)):
                    require(key==int(stable("dual-point-v1",row["digest"],row["seed"],row["seat"],row["strict"],i)[:15],16)
                            and key not in tapes and len(ys)==len(ids),"Secondary tape mismatch")
                    require(all(w in (0,1) and end>=z["menu"]["turn"] for w,end in ys),"Secondary terminal labels")
                    tapes.add(key)
                    nn+=len(ys)
        require(nn==b["branches"] and t.metrics(bd["hold"],rebuild)==b["held"],"Secondary results mismatch")
        bridge=dict(branches=nn,coverage={k:dict(v) for k,v in cover.items()},held=b["held"])
    save(a.output,dict(verified=True,branches=n,tapes=len(tapes),realized=r["realized"],bridge_only=bridge))


if __name__=="__main__":
    main()
