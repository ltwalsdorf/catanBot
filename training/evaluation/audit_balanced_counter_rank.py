"""Verify term invariants, quote response events and fit-only rankers."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

from collect_public_afterstate_menus import stable
import train_balanced_counter_rank as t
from train_planning_v2 import save


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    d={}
    for k,h in r["hashes"].items():
        b=a.report.with_suffix(".model.json" if k=="model" else f".{k}.json.gz").read_bytes()
        require(sha256(b).hexdigest()==h,"Digest mismatch")
        d[k]=json.loads(b if k=="model" else decompress(b))
    seed=r["meta"]["seed"]
    jobs={k:[(seed+o+i,i%6,s,u) for i in range(42) for s in range(4) for u in (False,True)]
          for k,o in (("fit",0),("hold",2000))}
    require(stable(jobs)==r["meta"]["plan"],"Schedule changed")
    volumes={}
    for k,part in jobs.items():
        require([tuple(z["job"]) for z in d["census"][k]]==part,"Seat/order mismatch")
        require(t.plan(d["census"][k],t.CAP[k])==d["plan"][k],"Frozen sampling changed")
        require({z:len(v) for z,v in d["plan"][k].items()}==r["counts"][k],"Counts mismatch")
        volumes[k]={str(u).lower():{f:sum(z["broad"].get(f,0) for z in d["census"][k] if z["job"][3]==u)
                     for f in ("incoming","one_for_one","accept","reject","counter")} for u in (False,True)}
    tapes=set()
    total=0
    disagreements=None
    if r["supported"]:
        rebuilt={k:t.fit(d["fit"],m["point_weight"]) for k,m in d["model"].items()}
        require(rebuilt==d["model"],"Fit-only exact reconstruction")
        for k in jobs:
            p=[row for g in d["plan"][k].values() for row in g]
            for row,z in zip(p,d[k],strict=True):
                m=z["menu"]
                require(row==z["row"] and stable(m)==row["digest"],"Menu mismatch")
                maker,seat,pay,good=m["offer"]
                anchor,neutral,balanced=m["moves"]
                require(anchor[0]==row["group"] and len(m["x"])==len(t.BASE),"Bad anchor")
                require(neutral[0]==balanced[0]=="counter" and
                        neutral[1][:2]==[maker,good] and balanced[1][0]==maker and
                        sum(neutral[1][2])==1 and neutral[1][2]!=pay and
                        sum(balanced[1][1])==2 and all(a<=b<=1 for a,b in zip(good,balanced[1][1],strict=True)) and
                        balanced[1][2]==[a+b for a,b in zip(neutral[1][2],pay,strict=True)] and
                        not any(a*b for a,b in zip(balanced[1][1],balanced[1][2],strict=True)),
                        "Alternative terms not matched")
                require(len(z["keys"])==t.TAPES,"Tape length")
                for i,(key,out) in enumerate(zip(z["keys"],z["outcomes"],strict=True)):
                    require(key==int(stable("balanced-counter-v1",row["job"],row["step"],i)[:15],16)
                            and key not in tapes and len(out)==3,"Invalid or repeated tape")
                    tapes.add(key)
                    for j,v in enumerate(out):
                        require(v["turn"]>=m["turn"] and v["win"] in (0,1)
                                and v["quoted"]==(m["moves"][j][0]=="counter"),"Invalid branch")
                        require(not v["exact_trade"] or (v["any_trade"] and v["reply"]=="accept"),
                                "Exact confirmation without acceptance")
                        require(v["any_trade"] or v["net"]==0,"Unconfirmed net gain")
                        if j in (1,2) and v["exact_trade"]:
                            require(v["net"]==0,"Confirmed balanced trade net mismatch")
                        require(min(v["focal_points"],v["maker_points"])>=0,"Invalid build count")
                        total+=1
        disagreements=sum(t.select(z["menu"],rebuilt["tempo"])!=t.select(z["menu"],rebuilt["terminal"])
                          for z in d["hold"])
        require(t.metrics(d["hold"],rebuilt)==r["held"],"Hold metrics differ")
    else:
        require(set(d)=={"census","plan"} and not r["held"],"Insufficient but opened outcomes")
    require(total==r["branches"],"Terminal count")
    save(a.output,dict(verified=True,branches=total,paired_futures=len(tapes),
                       model_disagreements=disagreements,volumes=volumes,held=r["held"]))


if __name__=="__main__":
    main()
