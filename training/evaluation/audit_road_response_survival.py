"""Audit frozen menus, distinct equal-cost edges and fit-only road ranker."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import train_road_response_survival as t
from audit_substitute_counter_rank import require


def verify(path):
    r=json.loads(path.read_bytes())
    docs=Path("docs")
    cat={x["id"]:x for x in json.loads((docs/"bots.json").read_bytes())}
    champ=(docs/cat[t.c.CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    for k,v in dict(champion=champ,graph=graph,source=Path(t.__file__).read_bytes(),
                    simulator=Path("simulator.py").read_bytes()).items():
        require(sha256(v).hexdigest()==r["meta"][k],"Exact input pin mismatch")
    t.c.init(str(docs/"runtime"),json.loads(champ),graph)
    d={}
    for k,h in r["hashes"].items():
        b=path.with_suffix(".model.json" if k=="model" else f".{k}.json.gz").read_bytes()
        require(sha256(b).hexdigest()==h,"File digest")
        d[k]=json.loads(b if k=="model" else decompress(b))
    jobs=t.schedule(r["meta"]["seed"])
    require(t.c.stable(jobs)==r["meta"]["schedule"],"Schedule changed")
    require(not ({x[0] for x in jobs["fit"]}&{x[0] for x in jobs["hold"]}),"Leaked boards")
    keys=set()
    replays=0
    for k,p in jobs.items():
        require([tuple(z["job"]) for z in d["census"][k]]==p,"Census population differed")
        require(t.plan(d["census"][k],t.CAP[k])==d["plan"][k],"Frozen plan differs")
        require({str(b).lower():sum(z["job"][3]==b for z in d["plan"][k]) for b in (False,True)}
                ==r["counts"][k],"Support differs")
        for mode in (False,True):
            probe=next((row for row in d["census"][k] if row["job"][3]==mode and row["selected"]),None)
            if probe:
                require(json.loads(json.dumps(t.census(tuple(probe["job"]))))==probe,"Census replay differed")
                replays+=1
        if r["supported"]:
            for rr,z in zip(d["plan"][k],d[k],strict=True):
                m=z["menu"]
                require(rr==z["row"] and t.c.stable(m)==rr["digest"],"Wrong frozen menu")
                a,b,c=m["arms"]
                require(all(a0["action"][0]=="road" and len(a0["x"])==len(t.FEATS) for a0 in (a,b,c))
                        and len({a0["action"][1][0] for a0 in (a,b,c)})==3,"Not three same-cost roads")
                require(m["responses"]>0 and b["portfolio"]>=max(a["portfolio"],c["portfolio"])
                        and c["worst"]>=a["worst"] and c["worst"]>b["worst"],"Proposal condition differs")
                require(all(len({site for site,depth in a0["sites"]})==len(a0["sites"]) and
                            all(depth in (0,1) for site,depth in a0["sites"]) for a0 in (a,b,c)),"Wrong continuation cost")
                require(len(z["keys"])==t.c.TAPES,"Tape count")
                for i,(key,pair) in enumerate(zip(z["keys"],z["outcomes"],strict=True)):
                    require(key not in keys and len(pair)==3 and key==int(t.c.stable(
                        "road-rival-response-v1",rr["job"],rr["step"],i)[:15],16),"Invalid future pairing")
                    require(all(o["win"] in (0,1) and o["turn"]>=m["turn"] and o["built"]==len(o["sites"])
                                for o in pair),"Invalid branch result")
                    keys.add(key)
            for mode in (False,True):
                i=next(i for i,row in enumerate(d[k]) if row["row"]["job"][3]==mode)
                require(json.loads(json.dumps(t.label(d["plan"][k][i])))==d[k][i],"Exact paired branch replay differed")
                replays+=1
    if r["supported"]:
        model=t.fit(d["fit"])
        require(model==d["model"],"Model did not rebuild on fit only")
        require(t.measure(d["hold"],model)==r["held"],"Held evaluation differs")
        for split in ("fit","hold"):
            for style in (False,True):
                rows=[z for z in d["plan"][split] if z["job"][3]==style]
                require(len({z["job"][0] for z in rows})>=8,"Insufficient distinct selected boards")
        passed=all(g["rank"]["edits"]>=4 and g["rank"]["wins"]>max(g[k]["wins"] for k in t.ARMS)
                   and all(g["rank"]["wins_"+h]>=g["incumbent"]["wins_"+h] for h in ("1","2"))
                   for g in r["held"].values())
        require(passed==r["diagnostic_pass"],"Gate mismatch")
    else:
        require(set(d)=={"census","plan"} and not r["held"],"Opened unsupported outcomes")
    require(3*len(keys)==r["branches"],"Wrong branch count")
    return dict(verified=True,exact_replays=replays,paired_futures=len(keys),branches=r["branches"],held=r["held"])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    t.c.save(a.output,verify(a.report))
