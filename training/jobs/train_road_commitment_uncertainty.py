"""Compare nominal and denial-aware funded expansion road proposals."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from subprocess import check_output

from board import INCIDENT, NEIGHBORS, TOUCHES
from planning_certified_finish import advance, initial, score
from simulator import Action, COSTS, available_road_sites, bank_rate
from train_contingent_maritime_funding import ROLLS, payout
from train_expert_disagreement import fit, locked, predict
from train_first_menu_prevalence_rank import digest
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_point_passage_rank as fw

SEED=52747000
BOARDS=72
KEYS=fw.KEYS
MARGIN=.04
SET=COSTS["settlement"]
BOTH=tuple(n+m for n,m in zip(SET,COSTS["road"],strict=True))


def accessible(buildings,roads,p):
    return {i for i,owner in enumerate(buildings) if owner is None and
            not any(buildings[j] for j in NEIGHBORS[i]) and any(roads[e]==p for e in INCIDENT[i])}


def best_sites(v,roads,b,quality):
    p=v.seat
    direct=accessible(b,roads,p)
    second=set()
    for edge in available_road_sites(b,roads,p):
        second.update(accessible(b,roads[:edge]+(p,)+roads[edge+1:],p)-direct)
    return [max((quality[i] for i in sites),default=0) for sites in (direct,second)]


def fund(hand,bank,cost,rates):
    deficits=[i for i,(n,d) in enumerate(zip(hand,cost,strict=True)) if n<d]
    if not deficits:
        return True
    if len(deficits)!=1:
        return False
    j,=deficits
    return cost[j]-hand[j]==1 and bank[j]>0 and any(
        i!=j and hand[i]>=cost[i]+rates[i] for i in range(5))


def utility(values,outcomes):
    return sum(w*max(q0*direct,.85*q1*second) for w,direct,second in outcomes for q0,q1 in [values])/36


def capture(bot,v,a,i,meta):
    p=v.seat
    if (v.phase!="main" or v.offer is not None or a.kind!="road" or a not in v.actions or
        not 3<=v.scores[p]<=7 or max(v.scores)>=9 or v.buildings.count((p,1))>=5 or
        v.roads.count(p)>13 or any(m.kind in ("city","settlement") for m in v.actions)):
        return None
    qa=bot.score(v,a)
    options=sorted(((bot.score(v,m),m) for m in v.actions if m.kind=="road" and m!=a),
                   key=lambda z:(-z[0],z[1].args))
    if not options or qa>=100:
        return None
    meta["legal"]+=1
    quality=[sum(6-abs(7-v.board.numbers[t]) for t in ts if v.board.numbers[t] and t!=v.robber)
             for ts in TOUCHES]
    targets={}
    for r in range(4):
        if r!=p and v.buildings.count((r,1))<5:
            for j in sorted(accessible(v.buildings,v.roads,r)):
                targets.setdefault(j,r)
    targets=sorted(targets.items(),key=lambda z:(-quality[z[0]],z[0]))[:4]
    if not targets:
        return None
    meta["denial"]+=1
    root=initial(v)
    rates=tuple(bank_rate(v.board.ports,v.buildings,p,r) for r in range(5))
    data=[]
    for q,m in [(qa,a)]+[(q,m) for q,m in options[:4] if qa-8<=q<100]:
        state=advance(root,p,v.board,m)
        if state.road_holder!=root.road_holder or score(state,p)>=10:
            if m==a:
                return None
            continue
        rolls=[]
        for r,w in ROLLS:
            hand,bank=payout(v.board,state,v.robber,r,p)
            rolls.append((w,fund(hand,bank,SET,rates),fund(hand,bank,BOTH,rates)))
        vals=[utility(best_sites(v,state.roads,state.buildings,quality),rolls)]
        for site,rival in targets:
            b=state.buildings[:site]+((rival,1),)+state.buildings[site+1:]
            vals.append(utility(best_sites(v,state.roads,b,quality),rolls))
        data.append((m,q,vals))
    if len(data)<2:
        return None
    meta["evaluated"]+=1
    def worst(t):
        return min(t[2])
    nominal=max(data,key=lambda t:(t[2][0],t[1],-t[0].args[0]))
    robust=max(data,key=lambda t:(.5*t[2][0]+.5*worst(t),t[1],-t[0].args[0]))
    if nominal[0]==robust[0] or robust[0]==a:
        return None
    meta["different"]+=1
    # Nominal proposal may equal the incumbent; keep both in the audit.
    arms=[data[0],nominal,robust]
    return dict(step=i,turn=v.turn,targets=[list(t) for t in targets],actions=[[m.kind,list(m.args)] for m,_,_ in arms],
          values=[vals for _,_,vals in arms],
          x=[[v.turn/100,v.scores[p]/10,sum(v.hand)/12,(q-qa)/8,
              (vals[0]-arms[0][2][0])/12] for _,q,vals in arms[1:]],
          uncertainty=[(worst(t)-worst(arms[0]))/12 for t in arms[1:]])


def trace(keys,target=None):
    s=fw.clock.core.source(*keys)
    meta=dict(legal=0,denial=0,evaluated=0,different=0)
    for i in range(20000):
        if s.game.winner is not None:
            break
        b,v=s.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==keys[2] and not guard and not locked(b):
            q=capture(b,v,a,i,meta)
            if q:
                if target is not None:
                    assert q==target
                    return s,v
                return {**dict(zip(KEYS,keys,strict=True)),"menus":{"economic":q},"counts":meta}
        s.advance(a)
    if target is not None or s.game.winner is None:
        raise ValueError("Missing requested menu or unfinished source")
    return {**dict(zip(KEYS,keys,strict=True)),"menus":{},"counts":meta}


def labels(task):
    r,n=task
    p=r["position"]
    s,v=trace(tuple(r[k] for k in KEYS),p)
    moves=[Action(k,tuple(a)) for k,a in p["actions"]]
    assert all(m in v.actions for m in moves) and moves[1]!=moves[2]!=moves[0]
    s.game.__dict__.pop("dice",None)
    key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+p["step"]
    ts=list(range(key*16,key*16+n))
    return dict(r,position=dict(p,tapes=ts,rollouts=[[branch(s,m,t,r["seat"]) for m in moves] for t in ts]))


def vector(p,j,rich):
    return p["x"][j-1]+([p["uncertainty"][j-1]] if rich else [])


def fit_heads(rows):
    return {k:fit([{"position":{"x":vector(p,j,rich),"rollouts":[[t[0],t[j]] for t in p["rollouts"]]}}
                  for r in rows for p in [r["position"]] for j in (1,2)
                  if p["actions"][j]!=p["actions"][0]]) for k,rich in (("plain",False),("robust",True))}


def measure(rows,models):
    out={}
    for strict in (False,True):
        ps=[r["position"] for r in rows if r["strict"]==strict]
        picks={}
        strength={}
        for k,rich in (("plain",False),("robust",True)):
            ranks=[max((predict(models[k],vector(p,j,rich)),j) for j in (1,2)
                       if p["actions"][j]!=p["actions"][0]) for p in ps]
            picks[k]=[j if v>=MARGIN else 0 for v,j in ranks]
            strength[k]=ranks
        order=sorted(range(len(ps)),key=lambda i:(-strength["plain"][i][0],i))
        keep=set(order[:sum(j>0 for j in picks["robust"])])
        picks["equal_plain"]=[q[1] if i in keep else 0 for i,q in enumerate(strength["plain"])]
        picks.update(natural=[0]*len(ps),nominal=[1]*len(ps),denial=[2]*len(ps))
        out[str(int(strict))]=dict(menus=len(ps),tapes=sum(len(p["tapes"]) for p in ps),
            edits={k:sum(p["actions"][j]!=p["actions"][0] for p,j in zip(ps,v,strict=True)) for k,v in picks.items()},
            different=sum(p["actions"][i]!=p["actions"][j] for p,i,j in zip(ps,picks["robust"],picks["equal_plain"],strict=True)),
            wins={k:[sum(t[j][0] for p,j in zip(ps,v,strict=True)
                for t in p["rollouts"][h*len(p["tapes"])//2:(h+1)*len(p["tapes"])//2]) for h in (0,1)]
                for k,v in picks.items()})
    return out


def gate(held):
    return all(d["different"]>=2 and all(d["wins"]["robust"][i]>=d["wins"]["natural"][i] for i in (0,1))
               and all(sum(d["wins"]["robust"])>=sum(w)+2 for k,w in d["wins"].items() if k!="robust")
               for d in held.values())


def coverage(rows):
    result=fw.clock.fw.coverage(rows)
    for strict in (False,True):
        counts=Counter()
        for r in rows:
            if r["strict"]==strict:
                counts.update(r["counts"])
        result[str(int(strict))]["candidate_menus"]=dict(counts)
    return result


def setup():
    fw.SEED=SEED
    fw.BOARDS=BOARDS
    fw.configure()
    i,h=fw.setup()
    return i,{**h,"road_commitment":digest(Path(__file__))}


def run(p,workers):
    i,h=setup()
    o=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,pins=h,
           scope="conditional diagnostic",files={},coverage={},gate=False)
    with ProcessPoolExecutor(workers,initializer=fw.clock.core.core.init,initargs=i) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(trace,fw.clock.fw.jobs(fold),chunksize=2))
            o["files"][fold+"_census"]=fw.clock.core.write_raw(p.with_suffix(f".{fold}_census.gz"),rows)
            o["coverage"][fold]=coverage(rows)
            sel=fw.clock.fw.select(rows,fold)
            print(fold,o["coverage"][fold],len(sel),flush=True)
            if not sel or (fold=="hold" and "model" not in o["files"]):
                save(p,o)
                continue
            z=list(pool.map(labels,((r,fw.TAPES[fold]) for r in sel)))
            o["files"][fold+"_labels"]=fw.clock.core.write_raw(p.with_suffix(f".{fold}_labels.gz"),z)
            if fold=="fit":
                m=fit_heads(z)
                f=p.with_suffix(".model.json")
                save(f,m)
                o["files"]["model"]=digest(f)
            o[fold]=measure(z,m)
            if fold=="hold":
                o["gate"]=gate(o[fold])
            save(p,o)
            print(fold,o[fold],flush=True)
    save(p,o)


def audit(p):
    o=json.loads(p.read_bytes())
    i,h=setup()
    assert (o["seed"],o["pins"])==(SEED,h)
    fw.clock.core.core.init(*i)
    def read(k):
        f=p.with_suffix(".model.json" if k=="model" else f".{k}.gz")
        assert digest(f)==o["files"][k]
        return json.loads(f.read_bytes() if k=="model" else gzip.decompress(f.read_bytes()))
    seen,used=set(),set()
    checks=0
    for fold in ("fit","hold"):
        if fold not in o["coverage"]:
            assert not o["gate"]
            break
        rows=read(fold+"_census")
        keys=[tuple(r[k] for k in KEYS) for r in rows]
        assert keys==fw.clock.fw.jobs(fold) and not seen.intersection(k[0] for k in keys)
        seen.update(k[0] for k in keys)
        assert coverage(rows)==o["coverage"][fold]
        sel=fw.clock.fw.select(rows,fold)
        if not sel or (fold=="hold" and "model" not in o["files"]):
            assert not o["gate"]
            continue
        z=read(fold+"_labels")
        for r,x in zip(sel,z,strict=True):
            q=x["position"]
            assert {**x,"position":{k:q[k] for k in r["position"]}}==r
            key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+q["step"]
            assert q["tapes"]==list(range(key*16,key*16+fw.TAPES[fold])) and not used.intersection(q["tapes"])
            assert len(q["rollouts"])==len(q["tapes"]) and all(len(t)==3 and all(
                w in (0,1) and end>=q["turn"] for w,end in t) for t in q["rollouts"])
            used.update(q["tapes"])
        for strict in (False,True):
            r,x=next((r,x) for r,x in zip(sel,z,strict=True) if r["strict"]==strict)
            assert labels((r,fw.TAPES[fold]))==x
            checks+=1
        if fold=="fit":
            m=read("model")
            assert fit_heads(z)==m
        assert measure(z,m)==o[fold]
        if fold=="hold":
            assert gate(o[fold])==o["gate"]
    d=dict(passed=True,exact_replays=checks,boards=len(seen),branches=3*len(used),report_sha256=digest(p))
    save(p.with_suffix(".audit.json"),d)
    print(d)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--workers",type=int,default=7)
    ap.add_argument("--audit",action="store_true")
    a=ap.parse_args()
    audit(a.output) if a.audit else run(a.output,a.workers)
