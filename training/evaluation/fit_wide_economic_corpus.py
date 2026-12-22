"""Pool only the three pinned fitting shards; evaluate a frozen nominee separately."""
from argparse import ArgumentParser
from collections import Counter
import gzip
import json
from pathlib import Path

from train_first_menu_prevalence_rank import digest
from train_planning_v2 import save
import train_wide_economic_corpus as source
from wide_economic_overlay import predict
import wide_economic_overlay as overlay

ROOT=Path("experiments/challengers")
FIT_IDS=(520,521,522)
HOLD_ID=523
HEADS=("plain","context")
MARGINS=(.025,.04,.06)


def read(shard,p):
    # This is independent from the collector's sampled terminal replay audit.
    # Reconfirm exact source partitions, selection, label and artifact hashes.
    o=json.loads(p.read_bytes())
    audit_path=p.with_suffix(".audit.json")
    a=json.loads(audit_path.read_bytes())
    _,h=source.setup()
    assert (o["shard"],o["seed"],o["boards"],o["pins"])==(shard,source.SEEDS[shard],source.BOARDS,h)
    assert o["scope"]==("fit only" if shard<3 else "untouched held diagnostic")
    assert a["passed"] and a["exact_replays"]==12 and a["report_sha256"]==digest(p)
    def load(k):
        f=p.with_suffix(".model.json" if k=="model" else f".{k}.gz")
        assert digest(f)==o["files"][k]
        return json.loads(f.read_bytes() if k=="model" else gzip.decompress(f.read_bytes()))
    if shard<3:
        assert digest(p.with_suffix(".model.json"))==o["files"]["model"]
    census=load("census")
    assert [tuple(r[k] for k in source.KEYS) for r in census]==source.jobs(shard)
    assert o["coverage"]==source.coverage(census)
    chosen,rows=source.select(census),load("labels")
    seen=set()
    for r,x in zip(chosen,rows,strict=True):
        q=x["position"]
        p0={k:v for k,v in q.items() if k not in ("tapes","rollouts")}
        assert source.canonical(p0)==r["position"]["sha"]
        assert all(x[k]==r[k] for k in source.KEYS)
        assert q["tapes"]==source.tapes(r,source.TAPES[shard]) and not seen.intersection(q["tapes"])
        assert len(q["rollouts"])==len(q["tapes"]) and all(len(t)==len(q["actions"])
            and all(w in (0,1) and end>=q["turn"] for w,end in t) for t in q["rollouts"])
        seen.update(q["tapes"])
    assert a["tapes"]==len(seen)
    assert a["branches"]==sum(len(r["position"]["tapes"])*len(r["position"]["actions"]) for r in rows)
    for s in (False,True):
        selected=[r for r in rows if r["strict"]==s]
        assert len({r["seed"] for r in selected})==len(selected)==source.QUOTA*len(source.KINDS)
        assert Counter(r["position"]["actions"][0][0] for r in selected)==dict.fromkeys(source.KINDS,source.QUOTA)
    return rows,dict(report=digest(p),audit=digest(audit_path),files=o["files"])


def evaluate(rows,model,head,margin):
    ans={}
    for strict in (False,True):
        p=[r["position"] for r in rows if r["strict"]==strict]
        c=Counter(dict(menus=len(p),tapes=0,natural=0,predicted=0,gain=0,edits=0,
                       first_gain=0,second_gain=0))
        transitions=Counter()
        for z in p:
            i=predict(z,model,head,margin)
            c["edits"]+=int(i!=0)
            if i:
                transitions[z["actions"][0][0]+">"+z["actions"][i][0]]+=1
            for j,t in enumerate(z["rollouts"]):
                delta=t[i][0]-t[0][0]
                c.update(dict(tapes=1,natural=t[0][0],predicted=t[i][0],gain=delta,
                              **{("first_gain" if j<len(z["rollouts"])//2 else "second_gain"):delta}))
        ans[str(int(strict))]=dict(c,transitions=dict(transitions))
    return ans


def aggregate(folds):
    out={}
    for s in ("0","1"):
        stats=Counter()
        shifts=Counter()
        for fold in folds:
            stats.update({k:v for k,v in fold[s].items() if k!="transitions"})
            shifts.update(fold[s]["transitions"])
        out[s]=dict(stats,transitions=dict(shifts))
    return out


def select_nominee(comparisons):
    eligible=[c for c in comparisons if all(c["pooled"][s]["gain"]>0 for s in ("0","1"))]
    if not eligible:
        return None
    # Equal sample sizes; gain counts and percentage point ordering coincide.
    best=max(eligible,key=lambda c:(min(c["pooled"][s]["gain"]/c["pooled"][s]["tapes"]
                                       for s in ("0","1")),
        -sum(c["pooled"][s]["edits"] for s in ("0","1")),c["head"]=="plain",c["margin"]))
    return {k:best[k] for k in ("head","margin")}


def fit():
    batches=[]
    pin={}
    for shard,n in enumerate(FIT_IDS):
        rows,check=read(shard,ROOT/f"{n}/paired.json")
        batches.append(rows)
        pin[str(n)]=check
    # Each fit fold is a different entire board seed band, no held archive accessed.
    boards=[{r["seed"] for r in rows} for rows in batches]
    assert len(set.union(*boards))==sum(map(len,boards))
    cv=[source.fit_models([r for k,z in enumerate(batches) if k!=i for r in z])
        for i in range(len(batches))]
    comparisons=[]
    for head in HEADS:
        for margin in MARGINS:
            folds=[evaluate(rows,model,head,margin) for rows,model in zip(batches,cv,strict=True)]
            comparisons.append(dict(head=head,margin=margin,folds=folds,pooled=aggregate(folds)))
    nominee=select_nominee(comparisons)
    pooled=source.fit_models([r for rows in batches for r in rows])
    return dict(scope="fit-only selection",sources=pin,fit_ids=list(FIT_IDS),
                collector_sha256=digest(Path(source.__file__)),selection_sha256=digest(Path(__file__)),
                overlay_sha256=digest(Path(overlay.__file__)),comparisons=comparisons,nominee=nominee,model=pooled,
                intervention="first eligible family/stage with prediction >= margin; one intervention per game")


def held(frozen):
    expected=json.loads(frozen.read_bytes())
    assert expected==fit(), "Frozen fit selection no longer matches fit-only archives"
    if expected["nominee"] is None:
        raise ValueError("No candidate nominated; do not open hold labels")
    rows,pin=read(3,ROOT/f"{HOLD_ID}/paired.json")
    n=expected["nominee"]
    result=evaluate(rows,expected["model"],n["head"],n["margin"])
    gate=all(d["gain"]>0 and min(d["first_gain"],d["second_gain"])>=0 for d in result.values())
    return dict(scope="conditional held diagnostic",frozen_sha256=digest(frozen),hold=pin,
                nominee=n,results=result,gate=gate)


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("--output",required=True,type=Path)
    a.add_argument("--held-frozen",type=Path)
    a.add_argument("--audit",action="store_true")
    q=a.parse_args()
    result=held(q.held_frozen) if q.held_frozen else fit()
    if q.audit:
        assert json.loads(q.output.read_bytes())==result
        print("Exact fit/selection recomputation passed")
    else:
        save(q.output,result)
        print({k:v for k,v in result.items() if k not in ("model","comparisons")})
