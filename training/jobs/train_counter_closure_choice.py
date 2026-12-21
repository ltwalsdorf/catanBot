"""Learn which collateral counter to offer from makers' literal confirmations."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from planning_v2 import production
from simulator import Action,Offer,bundle,bank_rate
from train_expert_disagreement import locked
from train_first_menu_prevalence_rank import digest
from train_incoming_point_funding import site_counts
from train_planning_v2 import save
from train_recent_pooled_economic_rank import memory
from train_substitute_counter_rank import branch,freeze
from train_counter_collateral_rank import capture as starter,gaps,move_cards,initialize
import train_point_passage_rank as fw

SEED=53647000
BOARDS=84
KEYS=fw.KEYS
QUOTA={"fit":24,"hold":12}


def capture(bot,v,a,i,seed):
    orig=starter(bot,v,a,i,seed)
    if orig is None:
        return None
    q=v.offer
    p,m=v.seat,q.maker
    ask,out=q.give.index(1),q.take.index(1)
    h=v.hand
    sites=site_counts(v)
    before=gaps(h,sites)
    literal=gaps(move_cards(h,out,ask),sites)
    rates=production(v.board,v.buildings,v.robber)
    options=[]
    for gift in range(5):
        if gift in (ask,out) or not h[gift]:
            continue
        after=gaps(move_cards(h,gift,ask),sites)
        # Keep other available point choices competitive with the original
        # deal, and exclude any that worsen the currently nearest recipe.
        if min(after)>min(literal) or min(after)>min(before):
            continue
        value=.25+min(before)-min(after)+.25*(min(literal)-min(after))+.25*(min(after)==0)
        requested_rate=bank_rate(v.board.ports,v.buildings,m,out)
        gift_rate=bank_rate(v.board.ports,v.buildings,m,gift)
        options.append(dict(gift=gift, action=["counter",[m,list(bundle([gift])),list(q.give)]], value=value,
           x=[v.turn/100,v.scores[p]/10,v.scores[m]/10,v.hand_sizes[m]/10,h[gift]/6,
              rates[m][gift],rates[m][out],rates[m][ask],(gift_rate-requested_rate)/2,
              v.bank[gift]/19,v.bank[out]/19,int(a.kind=="accept"),value,
              *(int(gift==j)-int(out==j) for j in range(5))]))
    if len(options)<2:
        return None
    own=next(j for j,o in enumerate(options) if o["action"]==orig["actions"][1])
    return dict(step=i,turn=v.turn,seat=p,maker=m,offer=orig["offer"],
                natural=orig["actions"][0],own=own,options=options)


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



def snapshot(r):
    p=r["position"]
    s,v=trace(tuple(r[k] for k in KEYS),p)
    assert v.seat==r["seat"] and Action("counter") in v.actions
    s.game.__dict__.pop("dice",None)
    return s


def move(z):
    return Action(z[0],freeze(z[1]))


def observe(s,a,p):
    g=deepcopy(s,memory(s))
    expected=Offer(p,*a.args)
    start=len(g.game.events)
    g.advance(a)
    for _ in range(40):
        if g.game.offer is None or g.game.winner is not None:
            trades=[e.data[0] for e in g.game.events[start:] if e.kind=="trade" and p in
                    (e.data[0].maker,e.data[0].target)]
            return [int(expected in trades),int(bool(trades))]
        bot,v=g.decision()
        g.advance(bot.choose(v))
    raise ValueError("Unresolved negotiation")


def closure(r):
    s=snapshot(r)
    p=r["position"]
    return dict(r,targets=[observe(s,move(o["action"]),p["seat"]) for o in p["options"]])


def fit(rows):
    x=np.asarray([o["x"] for r in rows for o in r["position"]["options"]])
    y=np.asarray([z[0] for r in rows for z in r["targets"]])
    # Weight each source menu equally despite differing legal option counts.
    weights=np.repeat([1/len(r["targets"]) for r in rows],[len(r["targets"]) for r in rows])
    weights/=weights.sum()
    center=np.average(x,axis=0,weights=weights)
    scale=np.maximum(.10,np.sqrt(np.average((x-center)**2,axis=0,weights=weights)))
    z=np.column_stack((np.ones(len(x)),(x-center)/scale))
    reg=np.diag([.08]+[.35]*x.shape[1])
    w=np.zeros(z.shape[1])
    for _ in range(12):
        pred=1/(1+np.exp(-np.clip(z@w,-20,20)))
        w-=np.linalg.solve(z.T@((weights*pred*(1-pred))[:,None]*z)+reg,
                           z.T@(weights*(pred-y))+reg@w)
    return dict(center=center.tolist(),scale=scale.tolist(),weights=w.tolist())


def choose(p,m):
    q=[]
    for o in p["options"]:
        z=np.r_[1.,(np.asarray(o["x"])-m["center"])/m["scale"]]
        logit=float(np.clip(z@m["weights"],-20,20))
        q.append(1/(1+np.exp(-logit)))
    j=max(range(len(q)),key=lambda i:(q[i]*p["options"][i]["value"],i==p["own"],-i))
    return j,[float(z) for z in q]


def labels(task):
    r,m,n=task
    p=r["position"]
    s=snapshot(r)
    j,prob=choose(p,m)
    moves=[move(z) for z in (p["natural"],p["options"][p["own"]]["action"],p["options"][j]["action"])]
    key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+p["step"]
    ts=list(range(key*16,key*16+n))
    def roll(a,t):
        o=branch(s,memory(s),a,t,p)
        return [o["win"],o["turn"],int(o["exact_trade"]),int(o["any_trade"])]
    # Record closures for all shortlist terms but only simulate the two
    # frozen counterproposals and incumbent action through the end.
    actual=[observe(s,move(o["action"]),p["seat"]) for o in p["options"]]
    return dict(r,nominee=j,probabilities=prob,targets=actual,tapes=ts,
                rollouts=[[roll(a,t) for a in moves] for t in ts])


def summarize(rows):
    out={}
    for strict in (False,True):
        ps=[r for r in rows if r["strict"]==strict]
        out[str(int(strict))]=dict(menus=len(ps),tapes=sum(len(r["tapes"]) for r in ps),
           different=sum(r["nominee"]!=r["position"]["own"] for r in ps),
           options=sum(len(r["targets"]) for r in ps),
           closed_options=sum(t[0] for r in ps for t in r["targets"]),
           results={k:[sum(t[j][metric] for r in ps for t in r["rollouts"]) for metric in (0,2,3)]
                    for j,k in enumerate(("natural","own","closure"))})
    return out


def gate(s):
    return all(d["different"]>=2 and d["results"]["closure"][1]>d["results"]["own"][1] and
               d["results"]["closure"][0]>=max(d["results"][k][0] for k in ("natural","own"))+2
               for d in s.values())


def setup():
    fw.SEED,fw.BOARDS=SEED,BOARDS
    fw.configure()
    fw.clock.fw.QUOTA=QUOTA
    i,h=fw.setup()
    return i,{**h,"counter_closure_choice":digest(Path(__file__))}


def run(p,workers):
    i,h=setup()
    out=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,pins=h,
             scope="conditional diagnostic",coverage={},files={},gate=False)
    with ProcessPoolExecutor(workers,initializer=initialize,initargs=i) as ex:
        for fold in ("fit","hold"):
            rows=list(ex.map(trace,fw.clock.fw.jobs(fold),chunksize=2))
            out["files"][fold+"_census"]=fw.clock.core.write_raw(p.with_suffix(f".{fold}_census.gz"),rows)
            out["coverage"][fold]=fw.clock.fw.coverage(rows)
            sel=fw.clock.fw.select(rows,fold)
            print(fold,out["coverage"][fold],len(sel),flush=True)
            if not sel:
                break
            if fold=="fit":
                z=list(ex.map(closure,sel))
                m=fit(z)
                f=p.with_suffix(".model.json")
                save(f,m)
                out["files"]["model"]=digest(f)
                out["fit"]={str(int(s)):[sum(len(r["targets"]) for r in z if r["strict"]==s),
                    sum(t[0] for r in z if r["strict"]==s for t in r["targets"])] for s in (False,True)}
            else:
                z=list(ex.map(labels,((r,m,fw.TAPES[fold]) for r in sel)))
                out["hold"]=summarize(z)
                out["gate"]=gate(out["hold"])
            out["files"][fold+"_labels"]=fw.clock.core.write_raw(p.with_suffix(f".{fold}_labels.gz"),z)
            save(p,out)
            print(fold,out[fold],flush=True)
    save(p,out)


def audit(p):
    meta=json.loads(p.read_bytes())
    i,h=setup()
    assert meta["pins"]==h
    initialize(*i)
    files=meta["files"]
    seen,used=set(),set()
    checks=0
    def read(k):
        f=p.with_suffix(".model.json" if k=="model" else f".{k}.gz")
        assert digest(f)==files[k]
        return json.loads(f.read_bytes() if k=="model" else gzip.decompress(f.read_bytes()))
    for fold in ("fit","hold"):
        if fold not in meta["coverage"]:
            break
        rows=read(fold+"_census")
        keys=[tuple(r[k] for k in KEYS) for r in rows]
        assert keys==fw.clock.fw.jobs(fold) and not seen.intersection(k[0] for k in keys)
        seen.update(k[0] for k in keys)
        assert meta["coverage"][fold]==fw.clock.fw.coverage(rows)
        sel=fw.clock.fw.select(rows,fold)
        if not sel:
            assert not meta["gate"]
            break
        z=read(fold+"_labels")
        for r,x in zip(sel,z,strict=True):
            assert all(x[k]==value for k,value in r.items())
            assert len(x["targets"])==len(r["position"]["options"]) and all(0<=a<=b<=1 for a,b in x["targets"])
            if fold=="hold":
                j,q=choose(r["position"],m)
                assert (x["nominee"],x["probabilities"])==(j,q)
                t0=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+r["position"]["step"]
                assert x["tapes"]==list(range(t0*16,t0*16+fw.TAPES[fold]))
                assert len(x["rollouts"])==len(x["tapes"]) and not used.intersection(x["tapes"])
                assert all(len(t)==3 and all(w in (0,1) and 0<=a<=b<=1 and end>=r["position"]["turn"]
                           for w,end,a,b in t) for t in x["rollouts"])
                used.update(x["tapes"])
        if fold=="fit":
            m=read("model")
            assert fit(z)==m
        else:
            assert summarize(z)==meta["hold"] and gate(meta["hold"])==meta["gate"]
        for s in (False,True):
            r,x=next((r,x) for r,x in zip(sel,z,strict=True) if r["strict"]==s)
            assert (closure(r) if fold=="fit" else labels((r,m,fw.TAPES[fold])))==x
            checks+=1
    result=dict(passed=True,exact_replays=checks,boards=len(seen),terminal_branches=3*len(used),report_sha256=digest(p))
    save(p.with_suffix(".audit.json"),result)
    print(result)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    ap.add_argument("--audit",action="store_true")
    a=ap.parse_args()
    audit(a.output) if a.audit else run(a.output,a.workers)
