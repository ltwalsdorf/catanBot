"""Audit frozen folds, ordering, matched futures, and fit-only checkpoints."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

from audit_substitute_counter_rank import require
import train_road_knight_replication as t


def verify(path):
    r=json.loads(path.read_bytes())
    d={}
    for k,digest in r["hashes"].items():
        b=path.with_suffix(".model.json" if k=="model" else f".{k}.json.gz").read_bytes()
        require(sha256(b).hexdigest()==digest,"Archive digest")
        d[k]=json.loads(b if k=="model" else decompress(b))
    jobs=t.schedule(r["meta"]["seed"])
    require(not ({x[0] for x in jobs["fit"]}&{x[0] for x in jobs["hold"]}),"Board leakage")
    require(t.c.stable(jobs)==r["meta"]["schedule"],"Schedule changed")
    for k,p in jobs.items():
        require([tuple(row["job"]) for row in d["census"][k]]==p,"Board, seat, order or regime changed")
        require(t.plan(d["census"][k],t.CAP[k])==d["plan"][k],"Sampling changed")
        require({key:len(z) for key,z in d["plan"][k].items()}==r["counts"][k],"Counts differ")
    seen=set()
    if r["supported"]:
        models={k:t.fit(d["fit"],v["features"]) for k,v in d["model"].items()}
        require(models==d["model"],"Model cannot be rebuilt without held outcomes")
        for k in jobs:
            for rr,row in zip((z for g in d["plan"][k].values() for z in g),d[k],strict=True):
                m=row["menu"]
                require(rr==row["row"] and t.c.stable(m)==rr["digest"],"Unplanned menu")
                a,b=m["moves"]
                require(a==["road",[m["edge"]]] and b==["knight",[]] and rr["group"]=="road-first"
                        and len(m["x"])==len(t.FEATS),"Incorrect literal road/Knight menu")
                require(len(row["keys"])==t.c.TAPES,"Tape count")
                for i,(key,pair) in enumerate(zip(row["keys"],row["outcomes"],strict=True)):
                    require(key not in seen and len(pair)==2 and key==int(t.c.stable(
                        "road-knight-replication-v1",rr["job"],rr["step"],i)[:15],16),"Unmatched future")
                    seen.add(key)
                    for j,q in enumerate(pair):
                        require(q["turn"]>=m["turn"] and q["win"] in (0,1) and
                                len(q["award"])==2 and all(x is None or m["turn"]<=x<=q["turn"] for x in q["award"]),
                                "Invalid terminal record")
                        require(all(q[k] is None or m["turn"]<=q[k]<=q["turn"]
                                    for k in ("edge_turn","rival_edge_turn","knight_turn")),"Invalid event time")
                        require(not (q["edge_turn"] is not None and q["rival_edge_turn"] is not None),
                                "Paid road got two owners")
                        if j==0:
                            require(q["edge_turn"]==m["turn"],"Incumbent did not build specified road")
                        if j==1:
                            require(q["knight_turn"]==m["turn"] and q["robber_tile"]!=m["current_tile"],
                                    "Alternate did not play the Knight")
        require(t.measure(d["hold"],models)==r["held"],"Held metrics differ")
    else:
        require(set(d)=={"census","plan"} and not r["held"],"Opened unsupported outcomes")
    require(len(seen)*2==r["branches"],"Incorrect terminal count")
    return dict(verified=True,paired_futures=len(seen),branches=r["branches"],held=r["held"])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    t.c.save(a.output,verify(a.report))
