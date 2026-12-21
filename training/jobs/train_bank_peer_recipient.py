"""Trade with the bank or a rival for the identical incoming resource."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
import json
from pathlib import Path
from subprocess import check_output

from planning_counteroffer import possible_builds
from planning_v2 import production
from planning_certified_finish import advance,initial
from simulator import Action, COSTS, Offer, bank_rate, covers
from resource_tracker import change
from train_expert_disagreement import fit, locked, predict
from train_first_menu_prevalence_rank import digest
from train_incoming_point_funding import site_counts, missing
from train_planning_v2 import save
from train_recent_pooled_economic_rank import memory,dice,sampled_future
from train_substitute_counter_rank import freeze
from train_paid_order_rank import initialize,match_budget
import train_point_passage_rank as fw

SEED=53747000
BOARDS=84
KEYS=fw.KEYS
MARGIN=.04
ARMS=("plain","recipient")


def group(p):
    return str(p["cost_delta"])


def rival_projection(hypotheses,give,take,projects):
    mass=0.
    gain=[0.,0.]
    for h,w in hypotheses.items():
        if not covers(h,take):
            continue
        mass+=w
        after=change(h,take,give)
        for j,k in enumerate(("city","settlement")):
            if k in projects and not covers(h,COSTS[k]) and covers(after,COSTS[k]):
                gain[j]+=w
    return [mass,*(x/max(mass,1e-12) for x in gain)]


def capture(bot,v,a,i,_seed):
    p=v.seat
    if (v.phase!="main" or v.offer is not None or a.kind!="offer" or
        Action("offer") not in v.actions or not 3<=v.scores[p]<=7 or max(v.scores)>=9):
        return None
    target,give,take=a.args
    if target is None or target==p or sum(take)!=1 or sum(n>0 for n in give)!=1:
        return None
    out=next(j for j,n in enumerate(give) if n)
    into=take.index(1)
    b=Action("bank",(out,into))
    if b not in v.actions:
        return None
    rate=bank_rate(v.board.ports,v.buildings,p,out)
    own=change(v.hand,give,take)
    bank=advance(initial(v),p,v.board,b).hand
    sites=site_counts(v)
    r=[(missing(bank,COSTS[k])-missing(own,COSTS[k])) if n else 0
       for n,k in zip(sites,("city","settlement"),strict=True)]
    extra=rate-sum(give)
    rates=production(v.board,v.buildings,v.robber)
    risk=rival_projection(bot.beliefs(target),give,take,possible_builds(v,target))
    return dict(step=i,turn=v.turn,seat=p,target=target,cost_delta=extra,
         actions=json.loads(json.dumps([[z.kind,z.args] for z in (a,b)])),
         x=[v.turn/100,v.scores[p]/10,v.scores[target]/10,max(v.scores)/10,sum(v.hand)/12,
            v.hand_sizes[target]/12,extra/4,sum(give)/4,rates[p][out],rates[p][into],
            *(z/5 for z in r),risk[0]],
         recipient=[*risk[1:],rates[target][out],rates[target][into],
             int(v.scores[target]==max(v.scores))*(risk[1]+risk[2]),((target-p)%4)/3])


def play(s,a,t,p):
    g=deepcopy(s,memory(s))
    g.game.dice=dice(t^0x326D59)
    sampled_future(g.game,t^0x326D3A)
    quote=Offer(p["seat"],*a.args) if a.kind=="offer" else None
    player,target=p["seat"],p["target"]
    deadline=p["turn"]+(target-player)%4
    exact=point=0
    first=True
    observing=quote is not None
    for _ in range(20000):
        if g.game.winner is not None:
            return [int(g.game.winner==player),g.game.turn,exact,point]
        if not first:
            bot,v=g.decision()
            a=bot.choose(v)
        first=False
        off,turn=len(g.game.events),g.game.turn
        g.advance(a)
        for e in g.game.events[off:]:
            if observing and e.kind=="trade":
                exact|=int(e.data[0]==quote)
            if e.kind=="build" and turn==deadline and e.data[0]==target and e.data[1] in ("city","settlement"):
                point=1
        observing &= g.game.offer is not None
    raise ValueError("Unfinished continuation")


def labels(task):
    r,n=task
    p=r["position"]
    s,v=trace(tuple(r[k] for k in KEYS),p)
    moves=[Action(k,freeze(args)) for k,args in p["actions"]]
    for m in moves:
        s.game.validate(m)
    assert Action("offer") in v.actions and moves[1] in v.actions
    s.game.__dict__.pop("dice",None)
    key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+p["step"]
    ts=list(range(key*16,key*16+n))
    return dict(r,position=dict(p,tapes=ts,rollouts=[[play(s,m,t,p) for m in moves] for t in ts]))


def trace(keys,target=None):
    s=fw.clock.core.source(*keys)
    for i in range(20000):
        if s.game.winner is not None:
            break
        b,v=s.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==keys[2] and not guard and not locked(b):
            q=capture(b,v,a,i,keys[0])
            if q:
                if target is not None:
                    assert q==target
                    return s,v
                return {**dict(zip(KEYS,keys,strict=True)),"menus":{"economic":q}}
        s.advance(a)
    if target is not None or s.game.winner is None:
        raise ValueError("Missing requested menu or unfinished source")
    return {**dict(zip(KEYS,keys,strict=True)),"menus":{}}


def vector(p,k):
    return p["x"]+({"plain":[],"recipient":p["recipient"]}[k])


def fit_heads(rows):
    return {k:fit([{"position":dict(r["position"],x=vector(r["position"],k))} for r in rows]) for k in ARMS}


def measure(rows,m):
    out={}
    for strict in (False,True):
        ps=[r["position"] for r in rows if r["strict"]==strict]
        values={k:[predict(m[k],vector(p,k)) for p in ps] for k in ARMS}
        edit={k:{i for i,v in enumerate(q) if v>=MARGIN} for k,q in values.items()}
        for k in ("plain",):
            edit[k+"_equal"]=match_budget(ps,values[k],edit["recipient"])
        edit.update(natural=set(),always=set(range(len(ps))))
        out[str(int(strict))]=dict(menus=len(ps),tapes=sum(len(p["tapes"]) for p in ps),
            signal={k:sum(any(p[k]) for p in ps) for k in ("recipient",)},
            cells={g:sum(group(p)==g for p in ps) for g in sorted({group(p) for p in ps})},
            edits={k:len(v) for k,v in edit.items()},
            different={k:len(edit["recipient"]^edit[k]) for k in ("plain_equal",)},
            exact={k:sum(t[int(i in v)][2] for i,p in enumerate(ps) for t in p["rollouts"])
                   for k,v in edit.items()},
            next_rival_points={k:sum(t[int(i in v)][3] for i,p in enumerate(ps) for t in p["rollouts"])
                      for k,v in edit.items()},
            wins={k:[sum(t[int(i in v)][0] for i,p in enumerate(ps)
                for t in p["rollouts"][j*len(p["tapes"])//2:(j+1)*len(p["tapes"])//2]) for j in (0,1)]
                for k,v in edit.items()})
    return out


def gate(held):
    for d in held.values():
        w=d["wins"]
        v=w["recipient"]
        if min(d["different"].values())<2 or any(v[i]<w["natural"][i] for i in (0,1)):
            return False
        if any(sum(v)<sum(value)+2 for k,value in w.items() if k!="recipient"):
            return False
    return True


def setup():
    fw.SEED=SEED
    fw.BOARDS=BOARDS
    fw.configure()
    i,h=fw.setup()
    return i,{**h,"bank_peer_recipient":digest(Path(__file__))}


def run(p,workers):
    i,h=setup()
    o=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,pins=h,
           scope="conditional diagnostic",files={},coverage={},gate=False)
    with ProcessPoolExecutor(workers,initializer=initialize,initargs=i) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(trace,fw.clock.fw.jobs(fold),chunksize=2))
            o["files"][fold+"_census"]=fw.clock.core.write_raw(p.with_suffix(f".{fold}_census.gz"),rows)
            o["coverage"][fold]=fw.clock.fw.coverage(rows)
            sel=fw.clock.fw.select(rows,fold)
            print(fold,o["coverage"][fold],len(sel),flush=True)
            if not sel:
                break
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
    initialize(*i)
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
        assert fw.clock.fw.coverage(rows)==o["coverage"][fold]
        sel=fw.clock.fw.select(rows,fold)
        if not sel:
            assert not o["gate"]
            break
        z=read(fold+"_labels")
        for r,x in zip(sel,z,strict=True):
            q=x["position"]
            assert {**x,"position":{k:q[k] for k in r["position"]}}==r
            key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+q["step"]
            assert q["tapes"]==list(range(key*16,key*16+fw.TAPES[fold])) and not used.intersection(q["tapes"])
            assert len(q["rollouts"])==len(q["tapes"]) and all(len(t)==2 and all(
                w in (0,1) and end>=q["turn"] and exact in (0,1) and point in (0,1) for w,end,exact,point in t) for t in q["rollouts"])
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
    d=dict(passed=True,exact_replays=checks,boards=len(seen),branches=2*len(used),report_sha256=digest(p))
    save(p.with_suffix(".audit.json"),d)
    print(d)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--workers",type=int,default=7)
    ap.add_argument("--audit",action="store_true")
    a=ap.parse_args()
    audit(a.output) if a.audit else run(a.output,a.workers)
