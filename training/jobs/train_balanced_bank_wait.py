"""Test if bank-versus-wait learning transfers across the incumbent’s default action."""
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
from train_opponent_order_rank import branch,threats

SEED=40347000
TAPES=dict(fit=4,hold=6)
MARGIN=.035


core=prior.core
PAID=("bank",)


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
    anchor_wait=int(a.kind=="end")
    sign=1 if anchor_wait else -1
    x=[v.turn/100,v.scores[j]/10,sum(v.hand)/12,
       sign*(bot.score(v,b)-bot.score(v,a))/10,
       *[sign*(b-a) for a,b in zip(s,t,strict=True)]]
    return dict(step=step,turn=v.turn,seat=j,actions=[core.packed(m) for m in (a,b)],x=x,threat=threats(v),anchor_wait=anchor_wait,standing=int(v.scores[j]>=5))


QUOTA=dict(fit=12,hold=10)
FLOOR=dict(fit=8,hold=6)


def trace(r,target=None):
    sim=source(*(r[k] for k in ("seed","order","seat","strict")))
    menus={}
    for step in range(20000):
        if sim.game.winner is not None:
            break
        bot,v=sim.decision()
        before=locked(bot)
        a=bot.choose(v)
        if v.seat==r["seat"] and not before and not locked(bot):
            p=capture(bot,v,a,step)
            if p is not None:
                key=p["anchor_wait"],p["standing"]
                menus.setdefault(key,p)
                if target is not None and step==target["step"]:
                    if p!=target:
                        raise ValueError("Balanced menu did not replay")
                    return p,sim
                if target is None and len(menus)==4:
                    return list(menus.values()),sim
        sim.advance(a)
    if target is not None or sim.game.winner is None:
        raise ValueError("Incomplete trace")
    return list(menus.values()),sim


def collect(args):
    r=dict(zip(("seed","order","seat","strict"),args,strict=True))
    p,_=trace(r)
    return {**r,"menus":p}


def schedule(census,f):
    counts,choices={},[]
    for strict in (False,True):
        for standing in (0,1):
            for wait in (0,1):
                q=[{**{k:r[k] for k in ("seed","order","seat","strict")},"position":p}
                   for r in census if r["strict"]==strict for p in r["menus"]
                   if p["anchor_wait"]==wait and p["standing"]==standing]
                q.sort(key=lambda r:sha256(f"{r['seed']}/{r['seat']}/{strict}/{standing}/{wait}".encode()).digest())
                count=len(q)
                boards,seats,orders=Counter(),Counter(),Counter()
                chosen=[]
                while q and len(boards)<QUOTA[f]:
                    r=min(q,key=lambda r:(boards[r["seed"]],seats[r["seat"]],orders[r["order"]]))
                    if boards[r["seed"]]:
                        break
                    chosen.append(r)
                    q.remove(r)
                    boards[r["seed"]]+=1
                    seats[r["seat"]]+=1
                    orders[r["order"]]+=1
                counts[f"{int(strict)}:{standing}:{wait}"]=dict(positions=count,boards=len(boards))
                choices.extend(chosen)
    ready=all(g["boards"]>=FLOOR[f] for g in counts.values())
    if not ready:
        return counts,[]
    # Same opportunity weight for both incumbent directions in each standing stratum.
    balanced=[]
    for strict in (False,True):
        for standing in (0,1):
            groups=[[r for r in choices if r["strict"]==strict and r["position"]["standing"]==standing
                     and r["position"]["anchor_wait"]==w] for w in (0,1)]
            n=min(map(len,groups))
            balanced.extend(groups[0][:n]+groups[1][:n])
    return counts,balanced


def label(args):
    r,n=args
    p,s=trace(r,r["position"])
    actions=[Action(k,tuple(x)) for k,x in p["actions"]]
    off=((r["seed"]*8+r["seat"]*2+int(r["strict"]))*20000+p["step"])*16
    keys=list(range(off,off+n))
    return {**r,"position":{**p,"keys":keys,"rollouts":[[branch(s,a,k,r["seat"]) for a in actions] for k in keys]}}


def vector(p,mode):
    x=p["x"]+[v for r in sorted(p["threat"],reverse=True) for v in r]
    if mode=="direction":
        sign=1 if p["anchor_wait"] else -1
        x += [sign,*[sign*v for v in p["x"][:4]]]
    return x


def canonical(p,pair):
    return pair if p["anchor_wait"] else pair[::-1]


def train(rows):
    return {k:fit([{"position":{"x":vector(r["position"],k),
                   "rollouts":[canonical(r["position"],y) for y in r["position"]["rollouts"]]}}
                   for r in rows]) for k in ("common","direction")}


def stats(rows,models):
    out={}
    for b in (False,True):
        for wait in (0,1):
            totals=Counter()
            halves=[Counter(),Counter()]
            edits=Counter()
            for r in rows:
                p=r["position"]
                if r["strict"]!=b or p["anchor_wait"]!=wait:
                    continue
                signed=1 if wait else -1
                choose=dict(anchor=0,alternate=1)
                choose.update({k:int(signed*predict(m,vector(p,k))>=MARGIN) for k,m in models.items()})
                edits.update(choose)
                edits["different"]+=choose["common"]!=choose["direction"]
                for i,y in enumerate(p["rollouts"]):
                    u=dict(n=1,**{k:y[j][0] for k,j in choose.items()})
                    totals.update(u)
                    halves[int(i>=len(p["rollouts"])//2)].update(u)
            out[f"{int(b)}:{wait}"]=dict(wins=totals,edits=edits,splits=halves)
    return out


def ready(out):
    return all(g["edits"]["direction"]>=5 and g["edits"]["different"]>=3
               and g["wins"]["direction"]>max(g["wins"][k] for k in ("anchor","common","alternate"))
               and all(s["direction"]>=max(s["anchor"],s["common"]) for s in g["splits"]) for g in out.values())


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
    report=dict(seed=a.seed,boards=a.boards,tapes=TAPES,gate={},quotas=QUOTA,floors=FLOOR,hashes={},passed=False,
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
            counts,rows=schedule(census,f)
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
