"""Isolate the value of opponent turn order in spend-or-wait ranking."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from copy import deepcopy
from pathlib import Path
from subprocess import check_output
import json

from planning_v2 import production
from planning_certified_finish import initial
from simulator import Action
from train_coverage_first_rank import source,write_raw
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_recent_pooled_economic_rank import memory,dice,sampled_future
import train_policy_vote_rank as prior
import train_exact_advisor_rank as sampling

SEED=40247000
TAPES=dict(fit=4,hold=6)
MARGIN=.035


core=prior.core
PAID=("road","bank","buy")


def threats(v):
    rates=production(v.board,v.buildings,v.robber)
    return [[v.scores[j]/10, v.hand_sizes[j]/12, v.development_sizes[j]/5,
             sum(rates[j]), v.knights_played[j]/5]
            for d in (1,2,3) for j in ((v.seat+d)%4,)]


def capture(bot,v,a,step):
    j=v.seat
    if (v.phase!="main" or v.offer is not None or max(v.scores)>=9
        or not 3<=v.scores[j]<=7 or a.kind not in (*PAID,"end")
        or a not in v.actions or any(m.kind in ("city","settlement") for m in v.actions)):
        return None
    if a.kind=="end":
        choices=[m for m in v.actions if m.kind in PAID]
        if not choices:
            return None
        b=max(choices,key=lambda m:(bot.score(v,m),m.kind,m.args))
    else:
        b=Action("end")
        if b not in v.actions:
            return None
    legal=[m for m in v.actions if m.kind in core.KINDS]
    if any(bot.score(v,m)>=100 for m in legal):
        return None
    root=initial(v)
    s,t=[core.signature(v,m,root) for m in (a,b)]
    # Opponent-order experiment is about discretionary spending, not taking points or awards.
    if max(s[0],t[0])>=10 or s[0]!=t[0]:
        return None
    paid=b if a.kind=="end" else a
    x=[v.turn/100,v.scores[j]/10,sum(v.hand)/12,
       (bot.score(v,b)-bot.score(v,a))/10, int(a.kind=="end"), *(int(paid.kind==k) for k in PAID),
       *[b-a for a,b in zip(s,t,strict=True)]]
    return dict(step=step,turn=v.turn,seat=j,actions=[core.packed(m) for m in (a,b)],x=x,threat=threats(v))


def branch(sim,a,k,seat):
    s=deepcopy(sim,memory(sim))
    g=s.game
    start=g.turn
    original=[g.score((seat+d)%4,False) for d in (1,2,3)]
    gained=[0,0,0]
    seen=False
    points=[0,0,0]
    g.dice=dice(k^0x326D59)
    sampled_future(g,k^0x326D3A)
    g.validate(a)
    s.advance(a)
    for _ in range(20000):
        if not seen:
            delta=min(3,max(0,g.turn-start))
            if g.turn>start:
                seen=g.turn>=start+4
                for i in range(delta):
                    earned=max(0,g.score((seat+i+1)%4,False)-original[i])
                    points[i]=max(points[i],earned)
                if g.winner is not None and g.winner!=seat:
                    gained[(g.winner-seat)%4-1]=1
        if g.winner is not None:
            return [int(g.winner==seat),g.turn,points,gained]
        bot,v=s.decision()
        s.advance(bot.choose(v))
    raise ValueError("Unfinished branch")


def trace(r,target=None):
    s=source(*(r[k] for k in ("seed","order","seat","strict")))
    for step in range(20000):
        if s.game.winner is not None:
            break
        bot,v=s.decision()
        was=locked(bot)
        a=bot.choose(v)
        if v.seat==r["seat"] and not was and not locked(bot):
            m=capture(bot,v,a,step)
            if m:
                if target is not None and m!=target:
                    raise ValueError("Spend/wait fork did not replay")
                return m,s
        s.advance(a)
    if target is not None or s.game.winner is None:
        raise ValueError("Unfinished scan")
    return None,s


def collect(args):
    r=dict(zip(("seed","order","seat","strict"),args,strict=True))
    p,_=trace(r)
    return {**r,"position":p}


def label(args):
    r,n=args
    p,s=trace(r,r["position"])
    actions=[Action(k,tuple(x)) for k,x in p["actions"]]
    off=((r["seed"]*8+r["seat"]*2+int(r["strict"]))*20000+p["step"])*16
    keys=list(range(off,off+n))
    return {**r,"position":{**p,"keys":keys,"rollouts":[[branch(s,a,k,r["seat"]) for a in actions] for k in keys]}}


def vector(p,mode):
    # Same public inputs and dimension; only order changes.
    raw=p["threat"]
    return p["x"]+[y for row in (raw if mode=="order" else sorted(raw,reverse=True)) for y in row]


def train(rows):
    return {m:fit([{"position":{**r["position"],"x":vector(r["position"],m)}} for r in rows])
            for m in ("sorted","order")}


def stats(rows,models):
    out={}
    for b in (False,True):
        totals=Counter()
        splits=[Counter(),Counter()]
        edits=Counter()
        observed=Counter()
        for r in (z for z in rows if z["strict"]==b):
            p=r["position"]
            picked=dict(anchor=0,alternate=1)
            picked.update({k:int(predict(v,vector(p,k))>=MARGIN) for k,v in models.items()})
            edits.update(picked)
            edits["different"]+=picked["sorted"]!=picked["order"]
            for i,y in enumerate(p["rollouts"]):
                x=dict(n=1,**{k:y[j][0] for k,j in picked.items()})
                for key,j in picked.items():
                    for d in range(3):
                        observed[key+f"_points_{d+1}"]+=y[j][2][d]
                        observed[key+f"_finishes_{d+1}"]+=y[j][3][d]
                totals.update(x)
                splits[int(i>=len(p["rollouts"])//2)].update(x)
        out[str(int(b))]=dict(wins=totals,edits=edits,splits=splits,first_lap=observed)
    return out


def ready(out):
    return all(g["edits"]["order"]>=6 and g["edits"]["different"]>=4
               and g["wins"]["order"]>max(g["wins"][k] for k in ("anchor","sorted","alternate"))
               and all(s["order"]>=max(s["anchor"],s["sorted"]) for s in g["splits"]) for g in out.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--boards",type=int,default=72)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<2000 or a.boards%6:
        p.error("Use disjoint complete order blocks")
    docs=Path("docs")
    cat={k["id"]:k for k in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=prior.PIN:
        raise ValueError("Wrong champion")
    report=dict(seed=a.seed,boards=a.boards,tapes=TAPES,gate={},hashes={},passed=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins={k:sha256(v).hexdigest() for k,v in dict(champion=champ,graph=graph,
                      job=Path(__file__).read_bytes(),simulator=Path("simulator.py").read_bytes()).items()})
    def raw(k,rows):
        report["hashes"][k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),rows)
    model=None
    with ProcessPoolExecutor(a.workers,initializer=prior.base.init,
                             initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for f,off in (("fit",0),("hold",2000)):
            jobs=[(a.seed+off+i,i%6,s,b) for i in range(a.boards) for b in (False,True) for s in range(4)]
            census=list(pool.map(collect,jobs,chunksize=3))
            raw(f+".census",census)
            counts,rows=sampling.schedule(census,f)
            report["gate"][f]=counts
            print(f,counts,flush=True)
            if not rows or (f=="hold" and model is None):
                continue
            labels=list(pool.map(label,((r,TAPES[f]) for r in rows)))
            raw(f,labels)
            if f=="fit":
                model=train(labels)
                path=a.output.with_suffix(".model.json")
                save(path,model)
                report["model_sha256"]=sha256(path.read_bytes()).hexdigest()
                print("frozen",report["model_sha256"],flush=True)
            else:
                report["hold"]=stats(labels,model)
                report["passed"]=ready(report["hold"])
    save(a.output,report)
    print(report.get("hold",{}),report["passed"],flush=True)


if __name__=="__main__":
    main()
