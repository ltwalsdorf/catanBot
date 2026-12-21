"""Rank legal cross-family proposals with independent teacher agreement."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from subprocess import check_output

from planning_winning_offer import policy
from simulator import Action
from train_expert_disagreement import fit, locked, predict
from train_first_menu_prevalence_rank import digest
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_point_passage_rank as fw
import train_coverage_first_rank as core
import validate_strong as standard

SEED=52847000
BOARDS=72
KEYS=fw.KEYS
MARGIN=.04
W55_PATH=Path("docs/models/planning-winning-offer-55.json")
W55=None


def initialize(*args):
    global W55
    fw.clock.core.core.init(*args)
    W55=json.loads(W55_PATH.read_bytes())


def agreement(moves,legal,anchor,baseline):
    """Require exact action agreement, after exclusions; never pool families."""
    votes=Counter(m for m in moves if m in legal)
    if not votes:
        return None
    candidate,n=votes.most_common(1)[0]
    if n<2 or candidate in (anchor,baseline):
        return None
    return candidate


def nominees(v,seed):
    for bot in (standard.bot("graph",seed,v.seat), standard.bot("frozen",seed,v.seat),
                policy(seed*4+v.seat,v.seat,W55)):
        yield bot.choose(v)


def capture(bot,v,a,i,meta,seed):
    p=v.seat
    if (v.phase!="main" or v.offer is not None or a not in v.actions or a.kind not in core.KINDS or
        not 3<=v.scores[p]<=7 or max(v.scores)>=9):
        return None
    values={m:bot.score(v,m) for m in v.actions if m.kind in core.KINDS}
    if max(values.values())>=100:
        return None
    legal={m for m,q in values.items() if m.kind!=a.kind and q>=values[a]-10}
    if len(legal)<2:
        return None
    meta["legal"]+=1
    control=max(legal,key=lambda m:(values[m],m.kind,m.args))
    opt=list(nominees(v,seed*20000+i))
    if any(m in legal for m in opt):
        meta["teacher"]+=1
    if any(n>=2 for n in Counter(m for m in opt if m in legal).values()):
        meta["consensus"]+=1
    candidate=agreement(opt,legal,a,control)
    if not candidate:
        return None
    root=core.initial(v)
    state=core.signature(v,a,root)
    alts=[core.signature(v,m,root) for m in (control,candidate)]
    if any(z[0]>=10 or z==state for z in alts):
        return None
    meta["different"]+=1
    x=[]
    for m,z in zip((control,candidate),alts,strict=True):
        x.append([v.turn/100,v.scores[p]/10,max(s for j,s in enumerate(v.scores) if j!=p)/10,
                  sum(v.hand)/12,*(b-c for b,c in zip(z,state,strict=True)),
                  *(int(m.kind==k)-int(a.kind==k) for k in core.KINDS),(values[m]-values[a])/10])
    return dict(step=i,turn=v.turn,actions=[core.packed(m) for m in (a,control,candidate)],
                teachers=[core.packed(m) for m in opt],x=x)


def trace(keys,target=None):
    s=fw.clock.core.source(*keys)
    meta=dict(legal=0,teacher=0,consensus=0,different=0)
    for i in range(20000):
        if s.game.winner is not None:
            break
        b,v=s.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==keys[2] and not guard and not locked(b):
            q=capture(b,v,a,i,meta,keys[0])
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
    return p["x"][j-1]


def fit_heads(rows):
    return {k:fit([{"position":{"x":vector(p,j,rich),"rollouts":[[t[0],t[j]] for t in p["rollouts"]]}}
                  for r in rows for p in [r["position"]] for j in ((2,) if rich else (1,))
                  if p["actions"][j]!=p["actions"][0]]) for k,rich in (("score",False),("agreement",True))}


def measure(rows,models):
    out={}
    for strict in (False,True):
        ps=[r["position"] for r in rows if r["strict"]==strict]
        picks={}
        strength={}
        for k,rich in (("score",False),("agreement",True)):
            ranks=[(predict(models[k],vector(p,2 if rich else 1,rich)),2 if rich else 1) for p in ps]
            picks[k]=[j if v>=MARGIN else 0 for v,j in ranks]
            strength[k]=ranks
        order=sorted(range(len(ps)),key=lambda i:(-strength["score"][i][0],i))
        keep=set(order[:sum(j>0 for j in picks["agreement"])])
        picks["equal_score"]=[q[1] if i in keep else 0 for i,q in enumerate(strength["score"])]
        picks.update(natural=[0]*len(ps),fixed_score=[1]*len(ps),fixed_agreement=[2]*len(ps))
        out[str(int(strict))]=dict(menus=len(ps),tapes=sum(len(p["tapes"]) for p in ps),
            edits={k:sum(p["actions"][j]!=p["actions"][0] for p,j in zip(ps,v,strict=True)) for k,v in picks.items()},
            different=sum(p["actions"][i]!=p["actions"][j] for p,i,j in zip(ps,picks["agreement"],picks["equal_score"],strict=True)),
            wins={k:[sum(t[j][0] for p,j in zip(ps,v,strict=True)
                for t in p["rollouts"][h*len(p["tapes"])//2:(h+1)*len(p["tapes"])//2]) for h in (0,1)]
                for k,v in picks.items()})
    return out


def gate(held):
    return all(d["different"]>=2 and all(d["wins"]["agreement"][i]>=d["wins"]["natural"][i] for i in (0,1))
               and all(sum(d["wins"]["agreement"])>=sum(w)+2 for k,w in d["wins"].items() if k!="agreement")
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
    return i,{**h,"teacher_agreement":digest(Path(__file__)),
              "winning_offer_55":digest(W55_PATH)}


def run(p,workers):
    i,h=setup()
    o=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,pins=h,
           scope="conditional diagnostic",files={},coverage={},gate=False)
    with ProcessPoolExecutor(workers,initializer=initialize,initargs=i) as pool:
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
