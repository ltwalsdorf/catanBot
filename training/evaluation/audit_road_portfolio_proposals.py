"""Audit frozen menus, distinct equal-cost edges and fit-only road ranker."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import train_road_portfolio_proposals as t
from audit_substitute_counter_rank import require


def verify(path):
    r=json.loads(path.read_bytes())
    d={}
    for k,h in r["hashes"].items():
        b=path.with_suffix(".model.json" if k=="model" else f".{k}.json.gz").read_bytes()
        require(sha256(b).hexdigest()==h,"File digest")
        d[k]=json.loads(b if k=="model" else decompress(b))
    jobs=t.schedule(r["meta"]["seed"])
    require(t.c.stable(jobs)==r["meta"]["schedule"],"Schedule changed")
    require(not ({x[0] for x in jobs["fit"]}&{x[0] for x in jobs["hold"]}),"Leaked boards")
    keys=set()
    for k,p in jobs.items():
        require([tuple(z["job"]) for z in d["census"][k]]==p,"Census population differed")
        require(t.plan(d["census"][k],t.CAP[k])==d["plan"][k],"Frozen plan differs")
        require({str(b).lower():sum(z["job"][3]==b for z in d["plan"][k]) for b in (False,True)}
                ==r["counts"][k],"Support differs")
        if r["supported"]:
            for rr,z in zip(d["plan"][k],d[k],strict=True):
                m=z["menu"]
                require(rr==z["row"] and t.c.stable(m)==rr["digest"],"Wrong frozen menu")
                a,b,c=m["arms"]
                require(all(a0["action"][0]=="road" and len(a0["x"])==len(t.FEATS) for a0 in (a,b,c))
                        and len({a0["action"][1][0] for a0 in (a,b,c)})==3,"Not three same-cost roads")
                require(b["solo"]>=max(a["solo"],c["solo"]) and c["portfolio"]>=max(a["portfolio"],b["portfolio"])
                        and len(c["sites"])==2,"Proposal condition differs")
                require(all(len({site for site,depth in a0["sites"]})==len(a0["sites"]) and
                            all(depth in (0,1) for site,depth in a0["sites"]) for a0 in (a,b,c)),"Wrong continuation cost")
                require(len(z["keys"])==t.c.TAPES,"Tape count")
                for i,(key,pair) in enumerate(zip(z["keys"],z["outcomes"],strict=True)):
                    require(key not in keys and len(pair)==3 and key==int(t.c.stable(
                        "road-portfolio-v1",rr["job"],rr["step"],i)[:15],16),"Invalid future pairing")
                    require(all(o["win"] in (0,1) and o["turn"]>=m["turn"] and o["built"]==len(o["sites"])
                                for o in pair),"Invalid branch result")
                    keys.add(key)
    if r["supported"]:
        model=t.fit(d["fit"])
        require(model==d["model"],"Model did not rebuild on fit only")
        require(t.measure(d["hold"],model)==r["held"],"Held evaluation differs")
    else:
        require(set(d)=={"census","plan"} and not r["held"],"Opened unsupported outcomes")
    require(3*len(keys)==r["branches"],"Wrong branch count")
    return dict(verified=True,paired_futures=len(keys),branches=r["branches"],held=r["held"])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    t.c.save(a.output,verify(a.report))
