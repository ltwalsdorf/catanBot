"""Audit warm donor trajectory and exact champion continuation replay."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import train_warm_donor_rank as t
from train_planning_v2 import save


def diagnostics(rows):
    out={}
    for q in rows:
        p=q["position"]
        g=out.setdefault(p["key"]+"/"+str(q["strict"]),Counter())
        g["menus"]+=1
        g["diverse_source"]+=q["mix"]=="diverse"
        signs=[b[0]-a[0] for a,b in p["outcomes"]]
        for x in signs:
            g[str(x)]+=1
        mid=len(signs)//2
        a,b=sum(signs[:mid]),sum(signs[mid:])
        g["both_positive"]+=a>0 and b>0
        g["same_half_gain"]+=max(0,a)+max(0,b)
        g["opposite_half_gain"]+=(b if a>0 else 0)+(a if b>0 else 0)
    return out


def audit(path):
    r=json.loads(path.read_bytes())
    m=r["meta"]
    for module,key in ((t,"source"),(t.learner,"learner")):
        if sha256(Path(module.__file__).read_bytes()).hexdigest()!=m[key+"_sha256"]:
            raise ValueError("Source pin mismatch")
    def get(k,z=True):
        return t.p.prior.read(path.with_suffix(f".{k}.json"+(".gz" if z else "")),r[k+"_sha256"],z)
    root=Path("docs")
    cat={x["id"]:x for x in json.loads((root/"bots.json").read_bytes())}
    champ,graph,old=[(root/cat[k]["path"]).read_bytes() for k in (t.p.prior.CONTROL,"graph-imitation",t.PRIOR_ID)]
    for k,value in dict(champion=champ,graph=graph,prior=old,simulator=Path("simulator.py").read_bytes()).items():
        assert sha256(value).hexdigest()==m[k+"_sha256"]
    t.init(str(root/"runtime"),json.loads(champ),graph,json.loads(old))
    raw=get("census")
    all_boards=set()
    replays=0
    for f,off in t.OFFSETS.items():
        expected=Counter((m["seed"]+i+off,i%6,s,b,f) for i in range(m["boards"])
                         for s in range(4) for b in (False,True))
        if expected!=Counter(tuple(q[k] for k in ("seed","order","seat","strict","mix")) for q in raw[f]):
            raise ValueError("Incorrect board/seat/order/lineup census")
        seeds={q["seed"] for q in raw[f]}
        assert not seeds&all_boards
        all_boards.update(seeds)
        for mode in (False,True):
            row=next(q for q in raw[f] if q["strict"]==mode and q["menus"])
            assert t.census(tuple(row[k] for k in ("seed","order","seat","strict","mix")))==row
            replays+=1
    counts,plan=t.schedule(raw)
    if counts!=r["coverage"] or plan!=get("plan"):
        raise ValueError("Outcome-free plan differs")
    result=dict(board_disjoint=True,fit_menus=0,held_menus=0,terminal_branches=0)
    if not plan:
        if "fit_sha256" in r or r["diagnostic_pass"]:
            raise ValueError("Unsupported labels were opened")
        return result
    rows={}
    seen=set()
    for f,n in t.TAPES.items():
        rows[f]=get(f)
        for a,b in zip(rows[f],plan[f],strict=True):
            q=a["position"]
            moves=q["actions"]
            if ({**a,"position":{k:v for k,v in q.items() if k not in ("tapes","outcomes")}}!=b
                or a["mix"]!=f or len(moves)!=2 or moves[0][0]==moves[1][0]
                or not 16<=q["turn"]<=48
                or any(k not in t.PAID for k,arg in moves)
                or q["direction"]!=">".join(k for k,_ in moves)
                or q["tapes"]!=t.p.keys(a,n) or seen.intersection(q["tapes"]) or len(q["outcomes"])!=n
                or any(len(pair)!=2 or any(w not in (0,1) or end<q["turn"] for w,end in pair)
                       for pair in q["outcomes"])):
                raise ValueError("Unexpected terminal label")
            seen.update(q["tapes"])
        for i in (0,len(rows[f])-1):
            assert t.label((f,plan[f][i]))==rows[f][i]
            replays+=1
    model=get("model",False)
    if model!=t.fit(rows["fit"],rows["diverse"]):
        raise ValueError("Fit-only rebuild differs")
    stats=t.metrics(rows["hold"],model)
    if stats!=r["hold"] or t.passes(stats)!=r["diagnostic_pass"]:
        raise ValueError("Held results differ")
    return dict(board_disjoint=True,fit_menus=len(rows["fit"]),diverse_menus=len(rows["diverse"]),held_menus=len(rows["hold"]),
                terminal_branches=2*len(seen),exact_replays=replays,signed_diagnostics={k:diagnostics(v) for k,v in rows.items()})


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("report",type=Path)
    a.add_argument("output",type=Path)
    a=a.parse_args()
    save(a.output,audit(a.report))


if __name__=="__main__":
    main()
