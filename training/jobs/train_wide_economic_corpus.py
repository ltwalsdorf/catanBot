"""Build reproducible broad legal-action outcome shards, then fit pooled utilities.

Three fit shards, one untouched diagnostic hold shard. No whole-game performance claim.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
from planning_certified_finish import score
from planning_v2 import production
from simulator import Action, bank_rate
from train_expert_disagreement import locked
from train_first_menu_prevalence_rank import digest
from train_planning_v2 import save
from train_project_menu_rank import pay
from train_recent_pooled_economic_rank import branch
import train_coverage_first_rank as core
import train_graph_proposal_strata as setup_ref

SEEDS=(53947000,54047000,54147000,54249000)
BOARDS=108
QUOTA=12
TAPES=(4,4,4,8)
KEYS=("seed","order","seat","strict")
KINDS=core.KINDS
STAGES=("early","late")
MARGIN=.04


def jobs(shard):
    return [(SEEDS[shard]+i,i%6,j,s) for i in range(BOARDS)
            for j in range(4) for s in (False,True)]


def canonical(p):
    return sha256(json.dumps(p,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def menu(b,v,a,i):
    j=v.seat
    own=v.scores[j]
    rival=max(x for k,x in enumerate(v.scores) if k!=j)
    if (v.phase!="main" or v.offer is not None or not 3<=own<=8 or max(v.scores)>=9
        or a.kind not in KINDS or a not in v.actions):
        return None
    legal={m:b.score(v,m) for m in v.actions if m.kind in KINDS}
    if max(legal.values())>=100:
        return None
    root=core.initial(v)
    def node(m):
        return root if m.kind=="end" else pay(v,root,m)
    if score(node(a),j)>=10:
        return None
    others=[]
    for k in KINDS:
        if k==a.kind:
            continue
        m=max((m for m in legal if m.kind==k),key=lambda m:(legal[m],m.args),default=None)
        if m is not None and score(node(m),j)<10:
            others.append(m)
    others.sort(key=lambda m:(legal[m],m.kind,m.args),reverse=True)
    if not others:
        return None
    opts=[a,*others[:2]]
    stage=STAGES[int(own>=6)]
    ctx=[(own-5.5)/3,(own-rival)/4,v.turn/100,sum(v.hand)/12]
    x=[]
    for m in opts:
        n=node(m)
        sig=core.signature(v,m,root)
        rates=production(v.board,n.buildings,v.robber)[j]
        # Action-local features only: no unseen cards or future draws.
        x.append([*(float(m.kind==k) for k in KINDS),legal[m]/10,
                  *sig,*(h/4 for h in n.hand),*rates,
                  *(bank_rate(v.board.ports,n.buildings,j,r)/4 for r in range(5))])
    return dict(step=i,turn=v.turn,stage=stage,actions=[core.packed(m) for m in opts],context=ctx,x=x)


def trace(keys,target=None):
    s=core.source(*keys)
    found={}
    for i in range(20000):
        if s.game.winner is not None:
            break
        b,v=s.decision()
        keep=locked(b)
        a=b.choose(v)
        if (v.seat==keys[2] and not keep and not locked(b) and a.kind in KINDS
            and v.phase=="main" and 3<=v.scores[v.seat]<=8 and max(v.scores)<9):
            g=a.kind+":"+STAGES[int(v.scores[v.seat]>=6)]
            if g not in found:
                p=menu(b,v,a,i)
                if p is not None:
                    q=dict(step=i,turn=v.turn,actions=p["actions"],stage=p["stage"],sha=canonical(p))
                    if target is not None and i==target["step"]:
                        if q!=target:
                            raise ValueError("Exact menu replay changed")
                        return s,v,p
                    found[g]=q
        if target is None and len(found)==len(KINDS)*len(STAGES):
            return {**dict(zip(KEYS,keys,strict=True)),"menus":found}
        s.advance(a)
    if target is not None or s.game.winner is None:
        raise ValueError("Replay missed exact requested menu or unfinished trajectory")
    return {**dict(zip(KEYS,keys,strict=True)),"menus":found}


def coverage(rows):
    return {str(int(s)):{k:{st:sum(any(q["actions"][0][0]==k and q["stage"]==st
                      for q in r["menus"].values()) for r in rows if r["strict"]==s)
                  for st in STAGES} for k in KINDS} for s in (False,True)}


def select(rows):
    """Balance natural family, market, stage, seat and order without outcomes.

    Never duplicate a board within a market; scarce natural families go first.
    """
    out=[]
    for strict in (False,True):
        pools={k:[(r,q) for r in rows if r["strict"]==strict for q in r["menus"].values()
                  if q["actions"][0][0]==k] for k in KINDS}
        used=set()
        for k in sorted(KINDS,key=lambda k:(len({r["seed"] for r,q in pools[k]}),k)):
            counts=Counter()
            for _ in range(QUOTA):
                avail=[(r,q) for r,q in pools[k] if r["seed"] not in used]
                if not avail:
                    raise ValueError(f"Insufficient distinct boards for {k}: {strict}")
                def key(item):
                    r,q=item
                    return (counts[q["stage"]],counts["seat",r["seat"]]+counts["order",r["order"]],
                            sha256(f'{r["seed"]}/{r["seat"]}/{q["step"]}/{k}'.encode()).digest())
                r,q=min(avail,key=key)
                used.add(r["seed"])
                counts.update([q["stage"],("seat",r["seat"]),("order",r["order"])])
                out.append({**{k:r[k] for k in KEYS},"position":q})
    return out


def tapes(r,n):
    key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+r["position"]["step"]
    return list(range(key*16,key*16+n))


def label(job):
    r,n=job
    s,v,p=trace(tuple(r[k] for k in KEYS),r["position"])
    moves=[Action(k,tuple(a)) for k,a in p["actions"]]
    assert len({m.kind for m in moves})==len(moves) and all(m in v.actions for m in moves)
    for m in moves:
        s.game.validate(m)
    s.game.__dict__.pop("dice",None)
    ts=tapes(r,n)
    return {**r,"position":{**p,"tapes":ts,"rollouts":[[branch(s,m,t,r["seat"]) for m in moves] for t in ts]}}


def features(p,head):
    x=np.asarray(p["x"])
    if head=="plain":
        return x
    return np.concatenate([x,*(x*h for h in p["context"])],axis=1)


def fit_models(rows):
    models={}
    for head in ("plain","context"):
        x,y,w=[],[],[]
        for r in rows:
            p=r["position"]
            f=features(p,head)
            u=np.mean(np.asarray(p["rollouts"])[:,:,0],axis=0)
            pairs=[(i,j) for i in range(len(f)) for j in range(i+1,len(f))]
            for i,j in pairs:
                x.append(f[j]-f[i]); y.append(u[j]-u[i]); w.append(1/len(pairs))
        x,y,w=map(np.asarray,(x,y,w)); w/=w.sum()
        scale=np.maximum(.12,np.sqrt(np.sum(w[:,None]*x*x,axis=0)))
        z=x/scale
        beta=np.linalg.solve(z.T@(w[:,None]*z)+.30*np.eye(z.shape[1]),z.T@(w*y))
        models[head]=dict(scale=scale.tolist(),weights=beta.tolist(),menus=len(rows),pairs=len(x))
    return models


def pick(p,m,head):
    f=features(p,head)
    z=(f-f[0])/np.asarray(m[head]["scale"])@np.asarray(m[head]["weights"])
    i=max(range(1,len(z)),key=lambda i:(z[i],-i))
    return i if z[i]>=MARGIN else 0


def fit_diagnostic(rows,m):
    ans={}
    for strict in (False,True):
        xs=[r["position"] for r in rows if r["strict"]==strict]
        ans[str(int(strict))]={"menus":len(xs),"tapes":sum(len(p["tapes"]) for p in xs),
            "branches":sum(len(p["tapes"])*len(p["actions"]) for p in xs),
            "family_counts":dict(Counter(p["actions"][0][0] for p in xs)),
            "stage_counts":dict(Counter(p["stage"] for p in xs)),
            "alternatives":dict(Counter(a[0] for p in xs for a in p["actions"][1:])),
            "fit_edits":{k:sum(pick(p,m,k)!=0 for p in xs) for k in m}}
    return ans


def setup():
    i,h=setup_ref.setup()
    return i,{**h,"wide_corpus":digest(Path(__file__)),
              "core":digest(Path(core.__file__))}


def run(p,shard,workers):
    i,h=setup()
    o=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
           shard=shard,seed=SEEDS[shard],boards=BOARDS,pins=h,files={},
           scope="fit only" if shard<3 else "untouched held diagnostic")
    with ProcessPoolExecutor(workers,initializer=core.core.init,initargs=i) as pool:
        rows=list(pool.map(trace,jobs(shard),chunksize=2))
        o["files"]["census"]=core.write_raw(p.with_suffix(".census.gz"),rows)
        o["coverage"]=coverage(rows)
        sel=select(rows)
        print(o["coverage"],"selected",len(sel),flush=True)
        save(p,o)
        z=list(pool.map(label,((r,TAPES[shard]) for r in sel)))
        o["files"]["labels"]=core.write_raw(p.with_suffix(".labels.gz"),z)
        if shard<3:
            m=fit_models(z)
            f=p.with_suffix(".model.json"); save(f,m)
            o["files"]["model"]=digest(f)
            o["fit_diagnostic"]=fit_diagnostic(z,m)
        else:
            o["held_menus"]=len(z)
        save(p,o)
        print(o,flush=True)


def audit(p):
    o=json.loads(p.read_bytes())
    shard=o["shard"]
    i,h=setup()
    assert (o["seed"],o["pins"])==(SEEDS[shard],h)
    core.core.init(*i)
    def read(k):
        f=p.with_suffix(".model.json" if k=="model" else f".{k}.gz")
        assert digest(f)==o["files"][k]
        return json.loads(f.read_bytes() if k=="model" else gzip.decompress(f.read_bytes()))
    rows=read("census")
    assert [tuple(r[k] for k in KEYS) for r in rows]==jobs(shard)
    assert coverage(rows)==o["coverage"]
    sel,z=select(rows),read("labels")
    used=set()
    for r,x in zip(sel,z,strict=True):
        q=x["position"]
        p0={k:v for k,v in q.items() if k not in ("tapes","rollouts")}
        assert canonical(p0)==r["position"]["sha"] and all(x[k]==r[k] for k in KEYS)
        assert q["tapes"]==tapes(r,TAPES[shard]) and not used.intersection(q["tapes"])
        assert len(q["rollouts"])==len(q["tapes"]) and all(len(t)==len(q["actions"]) and all(
            w in (0,1) and end>=q["turn"] for w,end in t) for t in q["rollouts"])
        used.update(q["tapes"])
    for s in (False,True):
        for k in KINDS:
            r,x=next((r,x) for r,x in zip(sel,z,strict=True) if r["strict"]==s and
                        r["position"]["actions"][0][0]==k)
            assert label((r,TAPES[shard]))==x
    if shard<3:
        m=read("model")
        assert fit_models(z)==m and fit_diagnostic(z,m)==o["fit_diagnostic"]
    d=dict(passed=True,exact_replays=12,tapes=len(used),
           branches=sum(len(r["position"]["tapes"])*len(r["position"]["actions"]) for r in z),
           report_sha256=digest(p))
    save(p.with_suffix(".audit.json"),d)
    print(d)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--shard",type=int,choices=range(4),default=0)
    ap.add_argument("--workers",type=int,default=7)
    ap.add_argument("--audit",action="store_true")
    a=ap.parse_args()
    audit(a.output) if a.audit else run(a.output,a.shard,a.workers)
