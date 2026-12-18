"""Check the frozen menu and label partitions, fitted weights, and archive totals."""
from argparse import ArgumentParser
from gzip import decompress
from hashlib import sha256
import json
from collections import Counter, defaultdict
import numpy as np
from pathlib import Path

from collect_public_afterstate_menus import stable
import train_replicated_menu_teacher as teacher


def require(ok, why):
    if not ok:
        raise ValueError(why)


def replication_diagnostics(rows):
    """Summarize shared-board uncertainty for exploratory teacher comparisons."""
    result={}
    for strict in (False, True):
        boards=defaultdict(lambda:np.zeros(4,dtype=int))
        moves=Counter()
        for r in rows:
            if r["strict"]!=strict:
                continue
            d=np.array(r["replication"])[:,:,0]
            a,j=r["indices"][:2]
            acts=r["position"]["actions"]
            moves[f"{acts[a]['move'][0]}>{acts[j]['move'][0]}"]+=1
            g=boards[r["seed"]]
            g[0]+=int((d[:,1]-d[:,0]).sum())
            g[1]+=len(d)
            if len(r["indices"])==3:
                g[2]+=int((d[:,1]-d[:,2]).sum())
                g[3]+=len(d)
        blocks=np.stack([boards[k] for k in sorted(boards)])
        rng=np.random.default_rng(329+int(strict))
        draws=blocks[rng.integers(len(blocks),size=(4096,len(blocks)))].sum(axis=1)
        totals=blocks.sum(axis=0)
        comparison={}
        for name,j in (("incumbent",0),("hash_control",2)):
            ok=draws[:,j+1]>0
            if totals[j+1]:
                comparison[name]=dict(delta=int(totals[j]),tapes=int(totals[j+1]),
                                      interval=np.quantile(draws[ok,j]/draws[ok,j+1],[.025,.975]).tolist())
        result[str(strict).lower()]=dict(boards=len(boards),moves=dict(moves),comparison=comparison)
    return result


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    q=json.loads(args.report.read_text())
    data={}
    for k,h in q["hashes"].items():
        raw=args.report.with_suffix(".model.json" if k=="model" else f".{k}.json.gz").read_bytes()
        require(sha256(raw).hexdigest()==h,f"Digest mismatch: {k}")
        data[k]=json.loads(raw if k=="model" else decompress(raw))
    total=0
    tapes=set()
    boards={}
    identity=("seed","seat","order","strict")
    for fold in ("fit","hold"):
        seedset=set()
        for r in data["census"][fold]:
            seedset.add(r["seed"])
        boards[fold]=len(seedset)
        shift=0 if fold=="fit" else 2000
        start=q["meta"]["seed"]+shift
        require(seedset==set(range(start,start+q["meta"]["boards"])),"Board partition")
        expected={(seed,seat,(seed-start)%6,strict) for seed in seedset
                  for seat in range(4) for strict in (False,True)}
        census={tuple(r[k] for k in identity):r for r in data["census"][fold]}
        require(len(census)==len(data["census"][fold]) and set(census)==expected,"Rotation coverage")
        seen=set()
        for r,z in zip(data["plan"][fold],data[fold],strict=True):
            ident=tuple(r[k] for k in identity)
            require(ident not in seen,"Multiple interventions in a source trajectory")
            seen.add(ident)
            require(census[ident]["slots"][r["slot"]]["menu_sha256"]==r["menu_sha256"],"Census mismatch")
            require(all(z[k]==val for k,val in r.items()) and stable(z["position"])==r["menu_sha256"],
                    "Frozen menu mismatch")
            if fold=="fit":
                indices=[0,*teacher.shortlist(z["discovery"],z["menu_sha256"])]
                streams=(("discovery","discover",teacher.DISCOVERY,len(z["position"]["actions"])),
                         ("replication","replicate",teacher.REPLICATE,len(indices)))
            else:
                picks={k:teacher.choose(z["position"],m) for k,m in data["model"].items()}
                require(picks==z["picks"],"Holdout action mismatch")
                indices=sorted({0,*picks.values()})
                streams=(("hold","hold",teacher.HOLD,len(indices)),)
            require(indices==z["indices"],"Wrong branch selected")
            for name,stream,n,m in streams:
                require(len(z[name])==n and all(len(x)==m for x in z[name]),"Tape or branch count")
                for i,branches in enumerate(z[name]):
                    t=teacher.key(r,stream,i)
                    require(t not in tapes,"Repeated tape across streams")
                    tapes.add(t)
                    require(all(w in (0,1) and t>=z["position"]["turn"] for w,t in branches),"Nonterminal label")
                    total+=len(branches)
        require(q["positions"][fold]==len(seen),"Positions mismatch")
    rebuilt={k:teacher.fit(data["fit"],m["context"]) for k,m in data["model"].items()}
    require(rebuilt==data["model"],"Fit-only rebuild mismatch")
    require(total==q["branches"],"Total mismatch")
    require(teacher.audit_fit(data["fit"])==q["fit"] and teacher.audit_held(data["hold"])==q["held"],
            "Results mismatch")
    teacher.save(args.output,dict(verified=True,branches=total,unique_tapes=len(tapes),boards=boards,
                                 forecast_only=True,held=q["held"],teacher_replication=replication_diagnostics(data["fit"])))


if __name__=="__main__":
    main()
