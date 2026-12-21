"""On paid-vs-paid menus, learn whether keeping the rival purchase executable matters."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from subprocess import check_output

from planning_certified_finish import advance, score, steps
from simulator import Action, COSTS, covers
from train_expert_disagreement import fit, locked, predict
from train_first_menu_prevalence_rank import digest
from train_planning_v2 import save
from train_project_menu_rank import pay
from train_recent_pooled_economic_rank import branch
import train_point_passage_rank as fw
import train_coverage_first_rank as core

SEED=53047000
BOARDS=60
KEYS=fw.KEYS
MARGIN=.04
ARMS=("plain","breadth","preservation")
KINDS=("road","bank","buy")
FOLLOW=("road","bank","buy","settlement","city")


def initialize(*args):
    fw.clock.core.core.init(*args)


def group(p):
    return "/".join(sorted(m[0] for m in p["actions"]))


def match_budget(ps, s, choices):
    out=set()
    for key in sorted({group(p) for p in ps}):
        candidates=[i for i,p in enumerate(ps) if group(p)==key]
        n=sum(i in choices for i in candidates)
        out.update(sorted(candidates,key=lambda i:(-s[i],i))[:n])
    return out


def follow(v, node, spent):
    actions=set(steps(node,v.seat,v.board,bank=True))
    if v.development_remaining-int(spent.kind=="buy")>0 and covers(node.hand,COSTS["buy"]):
        actions.add(Action("buy"))
    return actions


def describe(v,a,b):
    root=core.initial(v)
    left,right=(pay(v,root,m) for m in (a,b))
    if max(score(node,v.seat) for node in (left,right))>=10 or any(
        node.road_holder!=root.road_holder for node in (left,right)):
        return None
    fa,fb=follow(v,left,a),follow(v,right,b)
    ca,cb=(Counter(m.kind for m in fs) for fs in (fa,fb))
    can_ab,can_ba=b in fa,a in fb
    different_leaf=0
    if can_ab and can_ba:
        end_ab,end_ba=pay(v,left,b),pay(v,right,a)
        different_leaf=int(end_ab!=end_ba)
    breadth=[*(int(cb[k]>0)-int(ca[k]>0) for k in FOLLOW),
             (sum(cb.values())-sum(ca.values()))/20]
    preservation=[int(can_ab),int(can_ba),different_leaf,
                  int(cb[a.kind]>0)-int(ca[b.kind]>0)]
    return breadth,preservation


def capture(bot,v,a,i,_seed):
    p=v.seat
    if (v.phase!="main" or v.offer is not None or a.kind not in KINDS or a not in v.actions or
        not 3<=v.scores[p]<=7 or max(v.scores)>=9 or
        any(m.kind in ("city","settlement") for m in v.actions)):
        return None
    legal={m:bot.score(v,m) for m in v.actions if m.kind in KINDS}
    if max(legal.values())>=100:
        return None
    options=[m for m in legal if m.kind!=a.kind and legal[m]>=legal[a]-10]
    if not options:
        return None
    b=max(options,key=lambda m:(legal[m],m.kind,m.args))
    root=core.initial(v)
    sa,sb=(core.signature(v,m,root) for m in (a,b))
    if sa==sb:
        return None
    q=describe(v,a,b)
    if q is None:
        return None
    x=[v.turn/100,v.scores[p]/10,max(s for j,s in enumerate(v.scores) if j!=p)/10,
       sum(v.hand)/12,*(j-i for i,j in zip(sa,sb,strict=True)),
       *(int(b.kind==k)-int(a.kind==k) for k in KINDS),(legal[b]-legal[a])/10]
    return dict(step=i,turn=v.turn,actions=[core.packed(a),core.packed(b)],
                breadth=q[0],preservation=q[1],x=x)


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


def labels(task):
    r,n=task
    p=r["position"]
    s,v=trace(tuple(r[k] for k in KEYS),p)
    moves=[Action(k,tuple(a)) for k,a in p["actions"]]
    assert len(moves)==2 and all(m in v.actions for m in moves)
    s.game.__dict__.pop("dice",None)
    key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+p["step"]
    ts=list(range(key*16,key*16+n))
    return dict(r,position=dict(p,tapes=ts,rollouts=[[branch(s,m,t,r["seat"]) for m in moves] for t in ts]))


def vector(p,k):
    return p["x"]+({"plain":[],"breadth":p["breadth"],"preservation":p["breadth"]+p["preservation"]}[k])


def fit_heads(rows):
    return {k:fit([{"position":dict(r["position"],x=vector(r["position"],k))} for r in rows]) for k in ARMS}


def measure(rows,m):
    out={}
    for strict in (False,True):
        ps=[r["position"] for r in rows if r["strict"]==strict]
        values={k:[predict(m[k],vector(p,k)) for p in ps] for k in ARMS}
        edit={k:{i for i,v in enumerate(q) if v>=MARGIN} for k,q in values.items()}
        for k in ("plain","breadth"):
            edit[k+"_equal"]=match_budget(ps,values[k],edit["preservation"])
        edit.update(natural=set(),always=set(range(len(ps))))
        out[str(int(strict))]=dict(menus=len(ps),tapes=sum(len(p["tapes"]) for p in ps),
            signal={k:sum(any(p[k]) for p in ps) for k in ("breadth","preservation")},
            cells={g:sum(group(p)==g for p in ps) for g in sorted({group(p) for p in ps})},
            edits={k:len(v) for k,v in edit.items()},
            different={k:len(edit["preservation"]^edit[k]) for k in ("plain_equal","breadth_equal")},
            wins={k:[sum(t[int(i in v)][0] for i,p in enumerate(ps)
                for t in p["rollouts"][j*len(p["tapes"])//2:(j+1)*len(p["tapes"])//2]) for j in (0,1)]
                for k,v in edit.items()})
    return out


def gate(held):
    for d in held.values():
        w=d["wins"]
        v=w["preservation"]
        if min(d["different"].values())<2 or any(v[i]<w["natural"][i] for i in (0,1)):
            return False
        if any(sum(v)<sum(value)+2 for k,value in w.items() if k!="preservation"):
            return False
    return True


def setup():
    fw.SEED=SEED
    fw.BOARDS=BOARDS
    fw.configure()
    i,h=fw.setup()
    return i,{**h,"paid_order_rank":digest(Path(__file__))}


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
