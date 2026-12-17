"""Fit board-supported shrinkage and freeze a fresh exposure/paired outcome test."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from subprocess import check_output

import numpy as np

from audit_coverage_first_rank import read
from collect_public_afterstate_menus import family,menu,stable
from collect_search_teacher import init
from fit_dense_value import CONTROL,PIN
import train_coverage_first_rank as core
import train_pooled_economic_rank as pooled
from train_expert_disagreement import branch,locked
from train_distinct_turn_plans import memory
from train_planning_v2 import save
from train_shared_afterstate_rank import vector
from simulator import Action

CORPUS="df63b668e90767d5ac2913e68bff79c44c27379a6c2dee2ae2b3a476c5808741"
FLOOR=6
PRIOR=10
Z=1.28
MARGIN=.035
TAPES=4
NEW_FLOOR=6
SETUP={"floor":FLOOR,"prior":PRIOR,"z":Z,"margin":MARGIN,"new_floor":NEW_FLOOR,"tapes":TAPES}
_MODEL=None


def neighborhood(a,b):
    score=a["x"][pooled.FEATURES.index("source_score")]
    return f'{family(a["move"][0])}>{family(b["move"][0])}:'+("3-5" if score<=5 else "6-7")


def linear(a,b,compact):
    return float((np.array(vector(b,a,False))/compact["scale"])@compact["weights"])


def train():
    rows=read(Path("experiments/challengers/327/pooled.corpus.json.gz"),CORPUS,True)
    compact=pooled.fit(rows,False)
    by=defaultdict(lambda:defaultdict(list))
    for r in rows:
        a,b=r["menu"]
        y=sum(q[1][0]-q[0][0] for q in r["outcomes"])/len(r["outcomes"])
        by[neighborhood(a,b),str(r["strict"])][r["seed"]].append(y)
    supports={}
    for (key,strict),boards in sorted(by.items()):
        # Only the board is an independent unit. Multiple focal seats or
        # candidate evaluations at that board share its single mean.
        x=np.array([np.mean(v) for v in boards.values()])
        n=len(x)
        supports.setdefault(key,{})[strict]={"boards":n,"mean":float(x.mean()),
            "stdev":float(x.std(ddof=1)) if n>1 else 0.}
    return dict(compact=compact,supports=supports,setup=SETUP,corpus_sha256=CORPUS)


def assess(a,b,model):
    baseline=linear(a,b,model["compact"])
    stats=model["supports"].get(neighborhood(a,b),{})
    if any(stats.get(k,{}).get("boards",0)<FLOOR for k in ("False","True")):
        return baseline,None
    bounds=[]
    for k in ("False","True"):
        r=stats[k]; n=r["boards"]
        mean=(n*r["mean"]+PRIOR*baseline)/(n+PRIOR)
        # A conservative score with nonzero empirical noise floor. This is
        # a prespecified shrinkage rule, not a calibrated confidence level.
        bounds.append(mean-Z*max(.10,r["stdev"])/sqrt(n))
    return baseline,min(bounds)


def decide(p,model):
    a,*alt=p["actions"]
    vals=[assess(a,b,model) for b in alt]
    def pick(j):
        viable=[(q[j],-i) for i,q in enumerate(vals,1) if q[j] is not None and q[j]>=MARGIN]
        return -max(viable)[1] if viable else 0
    return (pick(0),pick(1)),any(q[1] is not None for q in vals)


def start(root,champ,graph,model):
    global _MODEL
    _MODEL=model
    init(root,champ,graph)


def census(args):
    seed,order,seat,strict=args
    sim=core.source(*args)
    totals=Counter(menus=0,supported=0,compact=0,gated=0)
    sample=None
    for i in range(20000):
        if sim.game.winner is not None:
            return dict(seed=seed,order=order,seat=seat,strict=strict,counts=dict(totals),sample=sample)
        bot,v=sim.decision()
        prior_lock=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and not prior_lock and not locked(bot) and (p:=menu(bot,v,a,i)) is not None:
            (compact,gated),some=decide(p,_MODEL)
            totals.update(menus=1,supported=int(some),compact=int(bool(compact)),gated=int(bool(gated)))
            if gated:
                value=stable(seed,seat,strict,i)
                if sample is None or value<sample["key"]:
                    sample=dict(key=value,menu=p,choices=[compact,gated])
        sim.advance(a)
    raise ValueError("Unfinished source game")


def coverage(rows):
    r={}
    for tag,b in (("ordinary",False),("strict",True)):
        q=[row for row in rows if row["strict"]==b]
        n=Counter()
        for row in q: n.update(row["counts"])
        r[tag]=dict(n)|dict(trajectories=len(q),gated_trajectories=sum(q0["sample"] is not None for q0 in q),
                          gated_boards=len({q0["seed"] for q0 in q if q0["sample"] is not None}))
    yes=all(v["gated_trajectories"]>=NEW_FLOOR and v["gated_boards"]>=4 for v in r.values())
    return r,yes


def label(row):
    p=row["sample"]["menu"]; choices=row["sample"]["choices"]
    sim=core.source(*(row[k] for k in ("seed","order","seat","strict")))
    for step in range(p["step"]+1):
        bot,v=sim.decision(); before=locked(bot); a=bot.choose(v)
        if step<p["step"]: sim.advance(a)
    if v.seat!=row["seat"] or before or locked(bot) or menu(bot,v,a,step)!=p or list(decide(p,_MODEL)[0])!=choices:
        raise ValueError("Frozen actionable menu did not replay")
    ids=sorted(set([0,*choices]))
    actions=[Action(k,tuple(args)) for k,args in [p["actions"][j]["move"] for j in ids]]
    for a in actions: sim.game.validate(a)
    base=((row["seed"]*4+row["seat"])*20000+step)*16
    tapes=list(range(base,base+TAPES))
    shared=memory(sim)
    return dict(seed=row["seed"],seat=row["seat"],strict=row["strict"],step=step,ids=ids,
          tapes=tapes,choices=choices,outcomes=[[branch(sim,shared,a,k,row["seat"]) for a in actions] for k in tapes])


def summaries(rows):
    s={}
    for tag,b in (("ordinary",False),("strict",True)):
        h=[Counter(n=0,anchor=0,compact=0,gated=0) for _ in range(2)]
        for r in rows:
            if r["strict"]!=b: continue
            ids=r["ids"]
            for j,q in enumerate(r["outcomes"]):
                x=h[j//2]; x["n"]+=1
                x["anchor"]+=q[0][0]
                x["compact"]+=q[ids.index(r["choices"][0])][0]
                x["gated"]+=q[ids.index(r["choices"][1])][0]
        s[tag]=[dict(x) for x in h]
    return s


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=34747000)
    p.add_argument("--boards",type=int,default=36)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<1000 or a.boards%6: p.error("Use complete order blocks")
    model=train()
    docs=Path("docs")
    cat={j["id"]:j for j in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=PIN: raise ValueError("Wrong incumbent")
    mp=a.output.with_suffix(".model.json")
    save(mp,model)
    meta=dict(seed=a.seed,boards=a.boards,setup=SETUP,champion_sha256=PIN,
              graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
              base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    with ProcessPoolExecutor(a.workers,initializer=start,initargs=(str(docs/"runtime"),json.loads(champ),graph,model)) as pool:
        jobs=[(a.seed+i,i%6,j,b) for i in range(a.boards) for b in (False,True) for j in range(4)]
        rows=list(pool.map(census,jobs))
        exposure,yes=coverage(rows)
        r=dict(meta=meta,exposure=exposure,labelled=yes,census_sha256=core.write_raw(a.output.with_suffix(".census.json.gz"),rows),
               model_sha256=sha256(mp.read_bytes()).hexdigest(),diagnostic_pass=False)
        if yes:
            cut=[q for q in rows if q["sample"] is not None]
            samples=[q for b in (False,True) for q in sorted([q for q in cut if q["strict"]==b],
                     key=lambda q:q["sample"]["key"])[:24]]
            z=list(pool.map(label,samples))
            r["rollouts_sha256"]=core.write_raw(a.output.with_suffix(".rollouts.json.gz"),z)
            r["hold"]=summaries(z)
            r["diagnostic_pass"]=all(all(h["gated"]>h["anchor"] and h["gated"]>=h["compact"] for h in x)
                                     for x in r["hold"].values())
    save(a.output,r)
    print("fresh exposure",exposure,"labelled",yes,flush=True)


if __name__=="__main__":
    main()
