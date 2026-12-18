"""Audit natural frontier labels, fit-only policies and the untouched paired audit."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

from collect_public_afterstate_menus import stable
import train_frontier_realization_rank as t
from train_planning_v2 import save


def require(ok,why):
    if not ok:
        raise ValueError(why)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    q=json.loads(a.report.read_text())
    d={}
    for k,h in q["hashes"].items():
        b=a.report.with_suffix(".model.json" if k=="model" else f".{k}.json.gz").read_bytes()
        require(sha256(b).hexdigest()==h,"Digest mismatch")
        d[k]=json.loads(b if k=="model" else decompress(b))
    seed=q["meta"]["seed"]
    jobs={k:[(seed+o+i,i%6,s,u) for i in range(30) for s in range(4) for u in (False,True)]
          for k,o in (("fit",0),("hold",2000))}
    require(stable(jobs)==q["meta"]["plan_sha256"],"Job digest")
    for k,items in jobs.items():
        require([tuple(r["job"]) for r in d["census"][k]]==items,"Rotation mismatch")
        require(t.plan(d["census"][k],t.CAP[k])==d["plan"][k],"Selection mismatch")
        require({s:len(v) for s,v in d["plan"][k].items()}==q["counts"][k],"Support mismatch")
    keys=set()
    labels=0
    if q["supported"]:
        model={k:t.fit(d["fit"],m["auxiliary"]) for k,m in d["model"].items()}
        require(d["model"]==model,"Not reproducible from fit only")
        for k in jobs:
            sel=[r for g in d["plan"][k].values() for r in g]
            for row,z in zip(sel,d[k],strict=True):
                m=z["menu"]
                require(row==z["row"] and stable(m)==row["digest"],"Menu changed")
                require(m["sites"] and m["road"][0]=="road" and m["other"][0]==row["group"] and
                        len(m["x"])==len(t.FEATURES),"Bad frontier menu")
                require(len(z["keys"])==t.TAPES,"Tape count")
                for i,(key,outs) in enumerate(zip(z["keys"],z["outcomes"],strict=True)):
                    require(key==int(stable("frontier-realization-v1",row["job"],row["step"],i)[:15],16)
                            and key not in keys and len(outs)==2,"Invalid or repeated tape")
                    keys.add(key)
                    for out in outs:
                        require(out["win"] in (0,1) and out["end"]>=m["turn"],"Nonterminal outcome")
                        require(out["blocked"] is None or 0<=out["blocked"]<=len(m["sites"]),"Invalid blocking count")
                        v,w=out["reachable"],out["funded"]
                        require((v is None and w is None) or (0<=w<=v<=len(m["sites"])),"Illegal funded site")
                        labels+=1
        require(t.summarize(d["hold"],model)==q["held"],"Held stats mismatch")
    else:
        require(set(d)=={"census","plan"} and not q["held"],"Unqualified labels opened")
    require(labels==q["branches"],"Bad branch count")
    agreement={}
    for part in d.get("hold",[]):
        regime=str(part["row"]["job"][3]).lower()
        g=agreement.setdefault(regime,{str(i):{"pairs":0,"road_win_delta":0} for i in (-1,0,1)})
        for other,road in part["outcomes"]:
            delta=int(t.target(road)-t.target(other))
            g[str(delta)]["pairs"]+=1
            g[str(delta)]["road_win_delta"]+=road["win"]-other["win"]
    save(a.output,dict(verified=True,branches=labels,distinct_futures=len(keys),held=q["held"],
                       nearby_payoff_vs_terminal=agreement))


if __name__=="__main__":
    main()
