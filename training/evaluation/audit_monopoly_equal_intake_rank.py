"""Audit frozen menus, equal Monopoly intake and fit-only ranker."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import train_monopoly_equal_intake_rank as t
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
    require(r["supported"]==all(min(group.values())>=8 for group in r["counts"].values()),
            "Support gate differs")
    require(r["meta"]["source"]==sha256(Path(t.__file__).read_bytes()).hexdigest()
            and r["meta"]["simulator"]==sha256(Path("simulator.py").read_bytes()).hexdigest(),
            "Runtime source hash differs")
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
                require(all(x["action"][0]=="monopoly" and len(x["action"][1])==1 and
                            0<=x["action"][1][0]<5 and x["take"]>0 and
                            len(x["x"])==len(t.FEATS) and 0<=x["denial"]<=1+1e-12
                            for x in (a,b,c)), "Invalid Monopoly menu")
                require(a["action"]!=b["action"] and a["take"]==b["take"] and
                        a["projects"]==b["projects"] and b["denial"]>=a["denial"]+.025 and
                        c["take"]>=a["take"], "Matching or intake control failed")
                require(m["leader"]!=m["seat"] and
                        m["leader_turn"]==m["turn"]+(m["leader"]-m["seat"])%4, "Leader window shifted")
                require(len(z["keys"])==t.c.TAPES,"Tape count")
                for i,(key,pair) in enumerate(zip(z["keys"],z["outcomes"],strict=True)):
                    require(key not in keys and len(pair)==3 and key==int(t.c.stable(
                        "monopoly-equal-intake-v1",rr["job"],rr["step"],i)[:15],16),"Invalid future pairing")
                    require(all(o["win"] in (0,1) and o["turn"]>=m["turn"] and
                                o["taken"]==arm["take"] and 0<=o["stolen_leader"]<=o["taken"] and
                                o["own_direct"]>=0 and o["leader_direct"]>=0 and
                                (o["leader_reached"] or not o["leader_direct"])
                                for o,arm in zip(pair,m["arms"],strict=True)), "Invalid terminal branch")
                    dedup={}
                    for arm,o in zip(m["arms"],pair,strict=True):
                        action=tuple(arm["action"][1])
                        require(action not in dedup or o==dedup[action],"Duplicate branch diverged")
                        dedup[action]=o
                    total+=len(dedup)
                    keys.add(key)
    if r["supported"]:
        model=t.fit(d["fit"])
        require(model==d["model"],"Model did not rebuild on fit only")
        held=t.measure(d["hold"],model)
        require(held==r["held"],"Held evaluation differs")
        passed=all(g["rank"]["edits"]>=4 and g["rank"]["wins"]>
                   max(g[k]["wins"] for k in t.ARMS) and
                   all(g["rank"]["wins_"+h]>=g["incumbent"]["wins_"+h]
                       for h in ("1","2")) for g in held.values())
        require(passed==r["diagnostic_pass"],"Incorrect diagnostic decision")
    else:
        require(set(d)=={"census","plan"} and not r["held"] and not r["diagnostic_pass"],"Opened unsupported outcomes")
    require(total==r["branches"],"Wrong branch count")
    return dict(verified=True,paired_futures=len(keys),branches=r["branches"],held=r["held"])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    t.c.save(a.output,verify(a.report))
