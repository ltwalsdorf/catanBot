"""Route a bounded economy portfolio after the first paid build."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from random import Random
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from planning_certified_finish import initial
from planning_economy_beam import access
from planning_v2 import production
from simulator import COSTS,bank_rate
from train_competing_project_rank import dice,prior,source,write_raw
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_project_menu_rank import min_deficit,pay

SEED=41847000
ARMS=("anchor","city","settlement")
PAID=("bank","road","buy","end")


def portfolio(v,built):
    from train_opening_economy_router import portfolio as opening
    j=v.seat
    rival=[v.scores[i] for i in range(4) if i!=j]
    return [*opening(v),float(built=="city"),v.turn/35,v.scores[j]/8,
            max(rival)/8,(v.scores[j]-max(rival))/5,sum(rival)/18]


def goal_gap(v,node,k):
    d=min_deficit(node.hand,COSTS[k])
    if k=="settlement" and not access(node.buildings,node.roads,v.seat):
        d+=2
    return d


def choose(bot,v,a,k):
    if (v.phase!="main" or v.offer is not None or a.kind not in PAID
            or max(v.scores)>=8 or not 2<=v.scores[v.seat]<=6
            or any(m.kind in ("city","settlement") for m in v.actions)):
        return a
    root=initial(v)
    advance=lambda m: root if m.kind=="end" else pay(v,root,m)
    target=goal_gap(v,advance(a),k)
    base=bot.score(v,a)
    if base>=100:
        return a
    out=[]
    for m in v.actions:
        if m.kind not in PAID or m==a:
            continue
        d=goal_gap(v,advance(m),k)
        # Preserve resources only for a genuinely closer reachable project.
        if d>=target:
            continue
        z=bot.score(v,m)
        if z>=100 or z<base-5:
            continue
        out.append((d,-z,m.kind,m.args,m))
    return min(out)[-1] if out else a


def play(r,k):
    s=source(*(r[j] for j in ("seed","order","seat","strict")))
    g=s.game
    g.dice=dice((r["seed"]*8+r["seat"]*2+r["strict"])^0x7F21)
    x=None
    trigger=None
    built=None
    edits=0
    changed_turn=None
    for step in range(20000):
        if g.winner is not None:
            return dict(x=x,trigger=trigger,win=int(g.winner==r["seat"]),edits=edits,turn=g.turn)
        bot,v=s.decision()
        was=locked(bot)
        a=bot.choose(v)
        if v.seat==r["seat"]:
            if v.phase=="main" and built is None and a.kind in ("city","settlement"):
                built=a.kind
            elif v.phase=="main" and built is not None and trigger is None:
                x=portfolio(v,built)
                trigger=[v.turn,step,built]
            if (k!="anchor" and trigger is not None and v.turn<trigger[0]+16
                    and changed_turn!=v.turn and not was and not locked(bot)):
                b=choose(bot,v,a,k)
                if b!=a:
                    g.validate(b)
                    edits+=1
                    changed_turn=v.turn
                    a=b
        s.advance(a)
    raise ValueError("Unfinished complete game")


def match(keys):
    r=dict(zip(("seed","order","seat","strict"),keys,strict=True))
    arms=[play(r,k) for k in ARMS]
    if any((pos["x"],pos["trigger"])!=(arms[0]["x"],arms[0]["trigger"]) for pos in arms):
        raise ValueError("Portfolio decisions preceded the shared first paid build")
    return {**r,"x":arms[0]["x"],"trigger":arms[0]["trigger"],"outcomes":[[p["win"],p["edits"],p["turn"]] for p in arms]}


def fit(rows):
    rows=[r for r in rows if r["x"] is not None]
    x=np.asarray([r["x"] for r in rows])
    y=np.asarray([[b[0]-a[0],c[0]-a[0]] for a,b,c in (r["outcomes"] for r in rows)])
    norm=np.sqrt(np.maximum(np.mean(x*x,axis=0),.03))
    z=x/norm
    w=np.linalg.solve(z.T@z+35*np.eye(x.shape[1]),z.T@y)
    # Compare against an unconditional action learned from the same match outcomes.
    per_style=[np.mean([d for d,r in zip(y,rows,strict=True) if r["strict"]==b],axis=0) for b in (False,True)]
    robust=np.min(per_style,axis=0)
    j=int(np.argmax(robust))
    return dict(scale=norm.tolist(),weights=w.tolist(),constant=j+1 if robust[j]>=.02 else 0)


def predict(x,model):
    values=(np.asarray(x)/model["scale"])@np.asarray(model["weights"])
    ix=int(np.argmax(values))
    return ix+1 if values[ix]>=.035 else 0


def assign(rows,model):
    return [predict(r["x"],model) if r["x"] is not None else 0 for r in rows]


def shuffle_controls(rows,picks,copies=64):
    """Permutation keeps arm frequencies, seat, order, eligibility, and style."""
    groups={}
    for i,r in enumerate(rows):
        if r["trigger"] is not None:
            key=tuple(r[k] for k in ("strict","seat","order"))
            groups.setdefault(key,[]).append(i)
    for repeat in range(copies):
        control=picks.copy()
        rng=Random(850123+repeat)
        for ids in groups.values():
            shuffled=[picks[i] for i in ids]
            rng.shuffle(shuffled)
            for i,k in zip(ids,shuffled,strict=True):
                control[i]=k
        yield control


def metrics(rows,model):
    out={}
    fitted=assign(rows,model)
    shuffled=list(shuffle_controls(rows,fitted))
    for strict in (False,True):
        c=Counter()
        for r,chosen in zip(rows,fitted,strict=True):
            if r["strict"]!=strict:
                continue
            picks=dict(anchor=0,city=1,settlement=2,constant=model["constant"] if r["trigger"] is not None else 0,router=chosen)
            c["games"]+=1
            c["triggered"]+=r["trigger"] is not None
            c["router_assignments"]+=chosen!=0
            c["different"]+=chosen!=model["constant"]
            for k,j in picks.items():
                w,e,t=r["outcomes"][j]
                c[k]+=w
                c[k+"_moves"]+=e
                c[k+"_edited_games"]+=bool(e)
                c[k+"_turns"]+=t
        perm_wins=[sum(r["outcomes"][j][0] for r,j in zip(rows,p,strict=True)
                       if r["strict"]==strict) for p in shuffled]
        c["shuffled_mean"]=sum(perm_wins)/len(perm_wins)
        c["shuffled_95pct"]=sorted(perm_wins)[int(.95*len(perm_wins))]
        out[str(int(strict))]=dict(c)
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--fit-boards",type=int,default=48)
    p.add_argument("--hold-boards",type=int,default=72)
    a=p.parse_args()
    if any(not 0<n<=600 or n%6 for n in (a.fit_boards,a.hold_boards)):
        p.error("Use disjoint whole order blocks")
    docs=Path("docs")
    catalog={k["id"]:k for k in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/catalog[k]["path"]).read_bytes() for k in (prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=prior.PIN:
        raise ValueError("Wrong champion")
    report=dict(seed=a.seed,boards={"fit":a.fit_boards,"hold":a.hold_boards},hashes={},passed=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins={k:sha256(z).hexdigest() for k,z in dict(champion=champ,graph=graph,
                      simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes()).items()})
    with ProcessPoolExecutor(a.workers,initializer=prior.base.init,
                             initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for split,off in (("fit",0),("hold",2000)):
            n=report["boards"][split]
            jobs=[(a.seed+off+i,i%6,s,b) for i in range(n) for s in range(4) for b in (False,True)]
            rows=list(pool.map(match,jobs,chunksize=3))
            report["hashes"][split]=write_raw(a.output.with_suffix(f".{split}.json.gz"),rows)
            if split=="fit":
                m=fit(rows)
                path=a.output.with_suffix(".model.json")
                save(path,m)
                report["model_sha256"]=sha256(path.read_bytes()).hexdigest()
            report[split]=metrics(rows,m)
            print(split,report[split],flush=True)
            if split=="hold":
                report["passed"]=all(d["router_edited_games"]>=12 and d["different"]>=12 and
                    d["router"]>=max(d[k] for k in ("anchor","constant","city","settlement","shuffled_95pct"))+
                                  .015*d["games"] for d in report[split].values())
    save(a.output,report)


if __name__=="__main__":
    main()
