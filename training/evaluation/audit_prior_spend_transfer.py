"""Audit intervention-free controls, randomized source prefixes and frozen ranking."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

import train_prior_spend_transfer as t
from audit_substitute_counter_rank import require


def verify(path):
    r=json.loads(path.read_bytes())
    d={}
    for k,h in r["hashes"].items():
        b=path.with_suffix(".model.json" if k=="model" else f".{k}.json.gz").read_bytes()
        require(sha256(b).hexdigest()==h,"Digest mismatch")
        d[k]=json.loads(b if k=="model" else decompress(b))
    jobs=t.schedule(r["meta"]["seed"])
    require(t.c.stable(jobs)==r["meta"]["schedule"],"Schedule differs")
    require(not ({x[0] for x in jobs["fit"]}&{x[0] for x in jobs["hold"]}),"Board overlap")
    plans,directions,enough=t.select(d["census"])
    require((plans,directions,enough)==(d["plan"],r["directions"],r["supported"]),"Plan selection differs")
    require({k:len(v) for k,v in plans.items()}==r["counts"],"Count mismatch")
    prefix_counts={}
    matched={}
    keys=set()
    for k,p in jobs.items():
        require([tuple(z["job"]) for z in d["census"][k]]==p,"Census population differs")
        lookup={tuple(z["job"]):z["prefix"] for z in d["census"][k]}
        prefix_counts[k]=sum(x is not None for x in lookup.values())
        for j,prefix in lookup.items():
            require(lookup[(*j[:4],not j[4])]==prefix,"Early source histories diverged before trigger")
            if prefix:
                options=prefix["options"]
                token=int(t.c.stable("prior-spend-v1",j[:4],prefix["step"])[:16],16)
                require(token==prefix["token"] and len(options)==prefix["denominator"] and
                        prefix["sampled"]==options[token%len(options)],"Source draw not reproducible")
                require(len({a[0] for a in options})==len(options) and all(
                    a[0] in t.PAID and a[0]!=prefix["anchor"][0] for a in options),"Source mixed illegal families")
        matched[k]=sum(x["job"][:4]==y["job"][:4] for x,y in zip(plans[k][::2],plans[k][1::2],strict=True))
        if enough:
            for row,z in zip(plans[k],d[k],strict=True):
                m=z["position"]
                derived={q:v for q,v in m.items() if q!="rollouts"}
                require(row==z["row"] and t.c.stable(derived)==row["digest"],"Unplanned menu")
                prefix=lookup[tuple(row["job"])]
                require(m["turn"]==prefix["turn"]+4 and t.c.stable(prefix)==row["prefix_digest"],
                        "Wrong audited turn")
                require(row["direction"]==">".join(a[0] for a in m["actions"]) and
                        len(m["x"])==len(t.core.FEATURES),"Invalid legal comparison")
                require(len(z["keys"])==t.TAPES,"Tape count differs")
                for i,(key,pair) in enumerate(zip(z["keys"],m["rollouts"],strict=True)):
                    require(key not in keys and len(pair)==2 and key==int(t.c.stable(
                        "prior-spend-outcomes-v1",row["job"],row["step"],i)[:15],16),"Invalid paired tape")
                    require(all(w in (0,1) and turn>=m["turn"] for w,turn in pair),"Unfinished continuation")
                    keys.add(key)
    if enough:
        models=t.fit(d["fit"])
        require(models==d["model"],"Checkpoint not fit-only")
        require(t.measure(d["hold"],models)==r["held"],"Held wins differ")
    else:
        require(set(d)=={"census","plan"} and not r["held"],"Opened unsupported outcomes")
    require(2*len(keys)==r["branches"],"Continuation count differs")
    return dict(verified=True,paired_futures=len(keys),branches=r["branches"],
                prefix_counts=prefix_counts,same_source_matches=matched,held=r["held"])


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    t.c.save(a.output,verify(a.report))
