"""Rank paid moves that preserve or execute a point project funded by the current dice roll."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from subprocess import check_output

from planning_certified_finish import initial, score
from planning_economy_beam import access
from simulator import Action, COSTS, bank_rate, covers
from train_project_menu_rank import pay
from train_expert_disagreement import fit, locked, predict
from train_first_menu_prevalence_rank import digest
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_point_passage_rank as fw

SEED=53847000
BOARDS=84
KEYS=fw.KEYS
MARGIN=.04
SOURCES=("roll",)
PAID=("city","settlement","road","buy","bank")
ARMS=("plain","receipt","project")


def cost(v,m):
    if m.kind=="end":
        return (0,)*5
    if m.kind=="bank":
        give=m.args[0]
        quantity=bank_rate(v.board.ports,v.buildings,v.seat,give)
        return tuple(quantity if i==give else 0 for i in range(5))
    return COSTS[m.kind]


def fresh_units(hand_before,payment):
    return sum(max(0,c-n) for c,n in zip(payment,hand_before,strict=True))


def point_option(node, seat, kind):
    if not covers(node.hand,COSTS[kind]):
        return False
    if kind=="city":
        return (seat,1) in node.buildings and node.buildings.count((seat,2))<4
    return node.buildings.count((seat,1))<5 and bool(access(node.buildings,node.roads,seat))


def retained(node, seat, move, kinds):
    # Executing a newly funded project is not the same as losing it.
    return tuple(int(move.kind==k or point_option(node,seat,k)) for k in kinds)


def capture(b,v,a,i,previous):
    if previous is None or v.phase!="main" or v.offer is not None or a.kind not in (*PAID,"end"):
        return None
    turn,hand,roll=previous
    s=v.seat
    if (turn!=v.turn or not 3<=v.scores[s]<=8 or a not in v.actions
        or max(v.scores)>=9):
        return None
    gain=[j-i for i,j in zip(hand,v.hand,strict=True)]
    if not any(gain) or min(gain)<0:
        return None
    root=initial(v)
    funded=tuple(k for k in ("city","settlement")
                 if point_option(root,s,k) and not covers(hand,COSTS[k]))
    if not funded:
        return None
    scores={m:b.score(v,m) for m in v.actions if m.kind in (*PAID,"end")}
    if max(scores.values())>=100:
        return None
    def node(m):
        return root if m.kind=="end" else pay(v,root,m)
    n=node(a)
    natural=retained(n,s,a,funded)
    for alt in sorted(scores,key=lambda m:(scores[m],m.kind,m.args),reverse=True):
        # Do not substitute one location for another of the same action family.
        if alt.kind==a.kind:
            continue
        z=node(alt)
        r=retained(z,s,alt,funded)
        if sum(r)!=sum(natural) and max(score(n,s),score(z,s))<10:
            break
    else:
        return None
    x=[v.turn/100,v.scores[s]/10,max(v.scores[j] for j in range(4) if j!=s)/10,
       sum(v.hand)/12,(scores[alt]-scores[a])/12,
       *(int(alt.kind==k)-int(a.kind==k) for k in (*PAID,"end"))]
    return dict(step=i,turn=v.turn,source="roll",roll=roll,prehand=list(hand),gain=gain,
                funded=list(funded),retained=[list(natural),list(r)],
                actions=[[m.kind,list(m.args)] for m in (a,alt)],x=x,
                receipt=[*(g/8 for g in gain),
                         (fresh_units(hand,cost(v,alt))-fresh_units(hand,cost(v,a)))/4],
                project=[score(z,s)-score(n,s),
                         *(r[funded.index(k)]-natural[funded.index(k)] if k in funded else 0
                           for k in ("city","settlement")),
                         (sum(z.hand)-sum(n.hand))/8])


def roll_receipt(game,v,a,focal):
    if (v.seat==focal and v.phase=="roll" and a.kind=="roll"
        and game.phase=="main" and 2<=game.previous_roll<=12 and game.previous_roll!=7):
        return (v.turn,tuple(v.hand),game.previous_roll)
    return None


def trace(keys,target=None):
    s=fw.clock.core.source(*keys)
    previous=None
    for i in range(20000):
        if s.game.winner is not None:
            if target is not None:
                raise ValueError("Replay missed the target")
            return {**dict(zip(KEYS,keys,strict=True)),"menus":{}}
        b,v=s.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==keys[2] and s.game.active==keys[2] and not guard and not locked(b):
            p=capture(b,v,a,i,previous)
            if p is not None:
                if target is not None:
                    assert p==target
                    return s,v
                return {**dict(zip(KEYS,keys,strict=True)),"menus":{"economic":p}}
        s.advance(a)
        previous=roll_receipt(s.game,v,a,keys[2])
    raise ValueError("Unfinished source")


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
    return p["x"]+(p["receipt"] if k!="plain" else [])+(p["project"] if k=="project" else [])


def fit_heads(rows):
    return {k:fit([{"position":dict(r["position"],x=vector(r["position"],k))} for r in rows]) for k in ARMS}


def measure(rows,m):
    out={}
    for strict in (False,True):
        ps=[r["position"] for r in rows if r["strict"]==strict]
        values={k:[predict(m[k],vector(p,k)) for p in ps] for k in ARMS}
        edit={k:{i for i,v in enumerate(q) if v>=MARGIN} for k,q in values.items()}
        for k in ("plain","receipt"):
            edit[k+"_equal"]=set(sorted(range(len(ps)),key=lambda i:(-values[k][i],i))[:len(edit["project"])])
        edit.update(natural=set(),always=set(range(len(ps))))
        out[str(int(strict))]=dict(menus=len(ps),tapes=sum(len(p["tapes"]) for p in ps),
            signal={k:sum(any(p[k]) for p in ps) for k in ("receipt","project")},
            sources={k:sum(p["source"]==k for p in ps) for k in SOURCES},
            edits={k:len(v) for k,v in edit.items()},
            different={k:len(edit["project"]^edit[k]) for k in ("plain_equal","receipt_equal")},
            wins={k:[sum(t[int(i in v)][0] for i,p in enumerate(ps)
                for t in p["rollouts"][j*len(p["tapes"])//2:(j+1)*len(p["tapes"])//2]) for j in (0,1)]
                for k,v in edit.items()})
    return out


def gate(held):
    for d in held.values():
        w=d["wins"]
        v=w["project"]
        if min(d["different"].values())<2 or any(v[i]<w["natural"][i] for i in (0,1)):
            return False
        if any(sum(v)<sum(value)+2 for k,value in w.items() if k!="project"):
            return False
    return True


def setup():
    fw.SEED=SEED
    fw.BOARDS=BOARDS
    fw.configure()
    i,h=fw.setup()
    return i,{**h,"post_roll_project":digest(Path(__file__))}


def run(p,workers):
    i,h=setup()
    o=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,pins=h,
           scope="conditional diagnostic",files={},coverage={},gate=False)
    with ProcessPoolExecutor(workers,initializer=fw.clock.core.core.init,initargs=i) as pool:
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
