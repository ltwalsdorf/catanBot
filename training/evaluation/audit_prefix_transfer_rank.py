"""Verify source partitions, replay receipts, and equal-budget transfer rankers."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

from collect_public_afterstate_menus import stable
import train_prefix_transfer_rank as t
from train_planning_v2 import save


def require(ok,message):
    if not ok:
        raise ValueError(message)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    rep=json.loads(a.report.read_text())
    raw={}
    for k,want in rep["hashes"].items():
        b=a.report.with_suffix(".model.json" if k=="model" else f".{k}.json.gz").read_bytes()
        require(sha256(b).hexdigest()==want,"Digest mismatch")
        raw[k]=json.loads(b if k=="model" else decompress(b))
    seed=rep["meta"]["seed"]
    plan={f:[(seed+d+i,i%6,s,u,k) for i in range(24) for s in range(4) for u in (False,True) for k in prefixes]
          for f,d,prefixes in (("fit",0,("incumbent","previous")),("hold",2000,("incumbent","outward")))}
    require(stable(plan)==rep["meta"]["schedule_sha256"],"Schedule mismatch")
    require(sum(r["edited"] for r in raw["census"]["hold"])==rep["outward_changes"],"Edit census mismatch")
    for f,rows in raw["census"].items():
        require([tuple(r["job"]) for r in rows]==plan[f],"Source mismatch")
        picked,counts=t.pick(rows,t.CAP[f])
        require(picked==raw["plan"][f] and counts==rep["counts"][f],"Plan mismatch")
        require(all(r["edited"] for r in rows if r["job"][-1]=="outward" and r["menus"]),"No opening edit")
        require(sum(r["duplicate_incumbent_states"] for r in rows)==rep["duplicate_incumbent_states"][f],
                "Dedup count mismatch")
        require({k:len(v) for k,v in picked.items()}==rep["planned"][f],"Exposure mismatch")
    n=0
    tapes=set()
    if rep["supported"]:
        model=t.build(raw["fit"])
        require(model==raw["model"] and model["control"]["samples"]==model["mixed"]["samples"],
                "Unreproducible or unequal fit")
        for f in plan:
            selected=[r for rows in raw["plan"][f].values() for r in rows]
            for r,z in zip(selected,raw[f],strict=True):
                require(r==z["row"] and stable(z["position"])==r["menu_hash"],"Menu mismatch")
                if f=="hold":
                    picks={k:t.choose(z,v) for k,v in model.items()}
                    require(picks==z["picks"] and sorted({0,*picks.values()})==z["indices"],"Hold actions changed")
                else:
                    require(z["indices"]==list(range(len(z["position"]["actions"]))) and not z["picks"],
                            "Fit alternatives pruned")
                require(len(z["tapes"])==t.TAPES,"Tape count")
                for i,(key,outs) in enumerate(zip(z["tapes"],z["outcomes"],strict=True)):
                    require(key==int(stable("prefix-transfer-v1",r["job"],r["step"],i)[:15],16)
                            and key not in tapes and len(outs)==len(z["indices"]),"Tape mismatch")
                    require(all(w in (0,1) and end>=z["position"]["turn"] for w,end in outs),"Bad label")
                    tapes.add(key)
                    n+=len(outs)
        require(t.outcomes(raw["hold"])==rep["held"],"Held metrics mismatch")
    else:
        require(set(raw)=={"census","plan"} and not rep["held"],"Unqualified labels")
    require(n==rep["branches"],"Branch count mismatch")
    save(a.output,dict(verified=True,branches=n,distinct_futures=len(tapes),
                       incumbent_overlap_dropped=rep["duplicate_incumbent_states"],
                       training_menus_per_model=raw.get("model",{}).get("control",{}).get("samples",0)))


if __name__=="__main__":
    main()
