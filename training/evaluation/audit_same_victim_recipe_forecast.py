"""Audit frozen menus, same-victim robber proposals and fit-only rankers."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import train_same_victim_recipe_forecast as t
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
    total=0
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
                require(all(x["action"][0]=="robber" and x["action"][1][1]==m["victim"] and
                            len(x["x"])==len(t.FEATS) for x in (a,b,c)) and
                        b["action"]!=c["action"],"Did not keep the same victim or compare distinct hexes")
                require(b["leader"]>=max(a["leader"],c["leader"]) and
                        c["recipe"]>=max(a["recipe"],b["recipe"]),"Wrong proposal scoring")
                require(len(z["keys"])==t.c.TAPES,"Tape count")
                for i,(key,pair) in enumerate(zip(z["keys"],z["outcomes"],strict=True)):
                    require(key not in keys and len(pair)==3 and key==int(t.c.stable(
                        "same-victim-recipe-forecast-v1",rr["job"],rr["step"],i)[:15],16),"Invalid future pairing")
                    require(all(o["win"]==int(o["winner"]==m["seat"]) and o["turn"]>=m["turn"] and
                                o["leader_finish"]==int(o["winner"]==m["leader"] and
                                     o["turn"]<=m["turn"]+(m["leader"]-m["seat"])%4) and
                                len(o["gain"])==4 for o in pair),"Invalid branch record")
                    require(len({o["stolen"] for o in pair})==1,"Initial theft not matched")
                    dedup={}
                    for arm,o in zip(m["arms"],pair,strict=True):
                        action=tuple(arm["action"][1])
                        require(action not in dedup or o==dedup[action],"Duplicate branch diverged")
                        dedup[action]=o
                    total+=len(dedup)
                    keys.add(key)
    if r["supported"]:
        model={k:t.fit(d["fit"],v["risk"]) for k,v in d["model"].items()}
        require(model==d["model"],"Model did not rebuild on fit only")
        require(t.measure(d["hold"],model)==r["held"],"Held evaluation differs")
    else:
        require(set(d)=={"census","plan"} and not r["held"],"Opened unsupported outcomes")
    require(total==r["branches"],"Wrong branch count")
    return dict(verified=True,paired_futures=len(keys),branches=r["branches"],held=r["held"])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    t.c.save(a.output,verify(a.report))
