"""Keep the requested receipt, but counter with a less costly resource."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from subprocess import check_output

from planning_v2 import production
from simulator import Action, COSTS, bundle, covers
from train_expert_disagreement import fit, locked, predict
from train_first_menu_prevalence_rank import digest
from train_incoming_point_funding import site_counts, missing
from train_planning_v2 import save
from train_recent_pooled_economic_rank import memory
from train_substitute_counter_rank import branch as negotiation,freeze
from train_paid_order_rank import initialize,match_budget
import train_point_passage_rank as fw

SEED=53547000
BOARDS=84
KEYS=fw.KEYS
MARGIN=.04
ARMS=("plain","recipe")


def group(p):
    return p["actions"][0][0]


def gaps(h,sites):
    return [missing(h,COSTS[k]) if n else 9 for n,k in zip(sites,("city","settlement"),strict=True)]


def move_cards(hand,outgoing,incoming):
    return tuple(n-int(i==outgoing)+int(i==incoming) for i,n in enumerate(hand))


def capture(bot,v,a,i,_seed):
    q=v.offer
    p=v.seat
    if (v.phase!="main" or q is None or q.target!=p or q.maker!=v.turn%4 or
        a.kind not in ("accept","reject") or a not in v.actions or Action("counter") not in v.actions or
        not 3<=v.scores[p]<=7 or max(v.scores)>=9 or sum(q.give)!=1 or sum(q.take)!=1 or
        not covers(v.hand,q.take)):
        return None
    ask,original=q.give.index(1),q.take.index(1)
    sites=site_counts(v)
    if not any(sites):
        return None
    hand=tuple(v.hand)
    accept=move_cards(hand,original,ask)
    accept_gaps=gaps(accept,sites)
    old=gaps(hand,sites)
    rates=production(v.board,v.buildings,v.robber)
    choices=[]
    for gift in range(5):
        if gift in (ask,original) or not hand[gift]:
            continue
        delivered=move_cards(hand,gift,ask)
        new=gaps(delivered,sites)
        # Better than simply taking the original one-for-one and no worse
        # than retaining the current hand on best reachable point distance.
        if min(new)>=min(accept_gaps) or min(new)>min(old):
            continue
        choices.append((min(new),sum(new),-hand[gift],rates[q.maker][gift],gift,new))
    if not choices:
        return None
    *_,gift,new=min(choices)
    counter=Action("counter",(q.maker,bundle([gift]),q.give))
    # Equal-count quote is a proposal only. The maker's ability and taste
    # are resolved by the actual reply and confirmation in each branch.
    return dict(step=i,turn=v.turn,seat=p,maker=q.maker,
         offer=[q.maker,p,list(q.give),list(q.take)],
         actions=json.loads(json.dumps([[m.kind,m.args] for m in (a,counter)])),
         x=[v.turn/100,v.scores[p]/10,v.scores[q.maker]/10,sum(hand)/12,
             v.hand_sizes[q.maker]/12,hand[original]/6,hand[gift]/6,hand[ask]/6,
             rates[p][original],rates[p][gift],rates[q.maker][original],rates[q.maker][gift],
             int(a.kind=="accept")],
         recipe=[*( (b-a)/5 for a,b in zip(accept_gaps,new,strict=True)),
                 *((b-a)/5 for a,b in zip(old,new,strict=True)),
                 int(min(new)==0),*(n/5 for n in sites)])


def labels(task):
    r,n=task
    p=r["position"]
    s,v=trace(tuple(r[k] for k in KEYS),p)
    moves=[Action(k,freeze(args)) for k,args in p["actions"]]
    assert moves[0] in v.actions and Action("counter") in v.actions
    for m in moves:
        s.game.validate(m)
    s.game.__dict__.pop("dice",None)
    key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+p["step"]
    ts=list(range(key*16,key*16+n))
    def pack(out):
        return [out["win"],out["turn"],int(out["exact_trade"]),int(out["any_trade"])]
    return dict(r,position=dict(p,tapes=ts,rollouts=[
        [pack(negotiation(s,memory(s),m,t,p)) for m in moves] for t in ts]))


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
    return p["x"]+({"plain":[],"recipe":p["recipe"]}[k])


def fit_heads(rows):
    return {k:fit([{"position":dict(r["position"],x=vector(r["position"],k))} for r in rows]) for k in ARMS}


def measure(rows,m):
    out={}
    for strict in (False,True):
        ps=[r["position"] for r in rows if r["strict"]==strict]
        values={k:[predict(m[k],vector(p,k)) for p in ps] for k in ARMS}
        edit={k:{i for i,v in enumerate(q) if v>=MARGIN} for k,q in values.items()}
        for k in ("plain",):
            edit[k+"_equal"]=match_budget(ps,values[k],edit["recipe"])
        edit.update(natural=set(),always=set(range(len(ps))))
        out[str(int(strict))]=dict(menus=len(ps),tapes=sum(len(p["tapes"]) for p in ps),
            signal={k:sum(any(p[k]) for p in ps) for k in ("recipe",)},
            cells={g:sum(group(p)==g for p in ps) for g in sorted({group(p) for p in ps})},
            edits={k:len(v) for k,v in edit.items()},
            different={k:len(edit["recipe"]^edit[k]) for k in ("plain_equal",)},
            exact={k:sum(t[int(i in v)][2] for i,p in enumerate(ps) for t in p["rollouts"])
                   for k,v in edit.items()},
            any_deal={k:sum(t[int(i in v)][3] for i,p in enumerate(ps) for t in p["rollouts"])
                      for k,v in edit.items()},
            wins={k:[sum(t[int(i in v)][0] for i,p in enumerate(ps)
                for t in p["rollouts"][j*len(p["tapes"])//2:(j+1)*len(p["tapes"])//2]) for j in (0,1)]
                for k,v in edit.items()})
    return out


def gate(held):
    for d in held.values():
        w=d["wins"]
        v=w["recipe"]
        if min(d["different"].values())<2 or any(v[i]<w["natural"][i] for i in (0,1)):
            return False
        if any(sum(v)<sum(value)+2 for k,value in w.items() if k!="recipe"):
            return False
    return True


def setup():
    fw.SEED=SEED
    fw.BOARDS=BOARDS
    fw.configure()
    i,h=fw.setup()
    return i,{**h,"counter_collateral":digest(Path(__file__))}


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
                w in (0,1) and end>=q["turn"] and 0<=exact<=closed<=1 for w,end,exact,closed in t) for t in q["rollouts"])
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
