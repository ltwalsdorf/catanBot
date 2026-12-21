"""Find build-now roads with actual near-term point paths in close races."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import gzip
import json
from pathlib import Path
from subprocess import check_output

from board import INCIDENT, settlement_site_open
from planning_certified_finish import advance, initial, score
from simulator import Action,COSTS,available_road_sites,covers
from train_first_menu_prevalence_rank import KEYS, core, digest, locked, tapes
from train_graph_proposal_strata import setup
from train_planning_v2 import save
from train_project_menu_rank import rates
from train_recent_pooled_economic_rank import dice, memory, sampled_future

SEEDS={"discovery":51847000,"replication":51849000}
BOARDS=72
SAMPLE=12
TAPES=4


def remedies(v,s):
    seat=v.seat
    b,r=s.buildings,s.roads
    out=[]
    if b.count((seat,1))<5:
        out.extend(Action("settlement",(j,)) for j in range(len(b))
                   if settlement_site_open(b,j) and any(r[e]==seat for e in INCIDENT[j]))
    if b.count((seat,2))<4:
        out.extend(Action("city",(j,)) for j,x in enumerate(b) if x==(seat,1))
    if s.road_holder!=seat:
        out.extend(a for e in available_road_sites(b,r,seat)
                   if advance(s,seat,v.board,a:=Action("road",(e,))).road_holder==seat)
    return out


def prospects(v,s,moves,threshold):
    """One frozen roll, accounting for visible robber and finite-bank payments."""
    options=[(m,score(advance(s,v.seat,v.board,m),v.seat)) for m in moves]
    n=0
    for w,g,_ in rates(v,s):
        h=tuple(x+y for x,y in zip(s.hand,g,strict=True))
        if score(s,v.seat)>=threshold or any(vp>=threshold and covers(h,COSTS[m.kind]) for m,vp in options):
            n+=w
    return n


def candidate(bot,v,a,step,counts):
    p=v.seat
    rival=max(v.scores[:p]+v.scores[p+1:])
    if a.kind!="end" or v.phase!="main" or v.offer is not None or not 5<=v.scores[p]<=8 or not 8<=rival<=9 or rival-v.scores[p]>1:
        return None
    roads=[m for m in v.actions if m.kind=="road"]
    if not roads:
        return None
    counts["eligible_end"]+=1
    if any(m.kind in ("city","settlement") for m in v.actions):
        return None
    if any(bot.score(v,m)>=100 for m in v.actions if m.kind in core.KINDS):
        return None
    root=initial(v)
    old=set(remedies(v,root))
    bar=max(v.scores[p]+1,rival)
    base=prospects(v,root,old,bar)
    counts["protected_menu"]+=1
    out=[]
    for r in roads:
        counts["paid_alternates"]+=1
        nxt=advance(root,p,v.board,r)
        vp=score(nxt,p)
        if vp>=10:
            continue
        new=set(remedies(v,nxt))
        added=sorted(new-old,key=lambda x:(x.kind,x.args))
        delta=vp-v.scores[p]
        if not delta and not added:
            continue
        now=prospects(v,nxt,new,bar)
        reachable=prospects(v,nxt,added,bar)
        counts["structural"]+=1
        if not delta and (reachable==0 or now<=base):
            continue
        counts["funded"]+=1
        out.append((delta,now-base,reachable,bot.score(v,r),-r.args[0],r,added))
    if not out:
        return None
    d,g,n,_,_,b,x=max(out,key=lambda q:q[:5])
    return dict(step=step,turn=v.turn,actions=[core.packed(a),core.packed(b)],rival=rival,
                own=v.scores[p],immediate=d,wait_pips=base,road_pips=base+g,
                new_path_pips=n,new_actions=[core.packed(m) for m in x])


def trace(k,target=None):
    sim=core.source(*k)
    counts=Counter()
    for i in range(20000):
        if sim.game.winner is not None:
            if target is not None:
                raise ValueError("Target vanished")
            return {**dict(zip(KEYS,k,strict=True)),"position":None,"funnel":dict(counts)}
        b,v=sim.decision()
        g=locked(b)
        a=b.choose(v)
        if v.seat==k[2] and sim.game.active==k[2] and not g and not locked(b):
            x=candidate(b,v,a,i,counts)
            if x:
                if target is not None:
                    assert x==target
                    return sim,v,a
                return {**dict(zip(KEYS,k,strict=True)),"position":x,"funnel":dict(counts)}
        sim.advance(a)
    raise ValueError("Source did not finish")


def short(sim,a,key,seat,begin):
    s=deepcopy(sim,memory(sim))
    g=s.game
    g.dice=dice(key^0x499F11)
    sampled_future(g,key^0x499D3C)
    g.validate(a)
    s.advance(a)
    for _ in range(6000):
        if g.winner is not None:
            return dict(status="terminal",focal_winner=int(g.winner==seat))
        b,v=s.decision()
        if v.seat==seat and g.active==seat and v.phase=="main" and v.offer is None and v.turn>begin:
            base=initial(v)
            pts=[core.packed(x) for x in v.actions if x.kind in ("city","settlement","road") and
                 score(advance(base,seat,v.board,x),seat)>v.scores[seat]]
            return dict(status="main",turn=v.turn,score=v.scores[seat],point_actions=pts)
        s.advance(b.choose(v))
    raise ValueError("Next turn did not arrive")


def label(r):
    p=r["position"]
    s,v,a=trace(tuple(r[k] for k in KEYS),p)
    k,args=p["actions"][1]
    b=Action(k,tuple(args))
    assert b in v.actions and a.kind=="end" and b.kind=="road"
    ts=tapes(r,TAPES)
    return {**r,"tapes":ts,"observed":[[short(s,x,t,r["seat"],p["turn"]) for x in (a,b)] for t in ts]}


def jobs(f):
    return [(SEEDS[f]+i,i%6,s,x) for i in range(BOARDS) for s in range(4) for x in (False,True)]


def select(rows):
    out=[]
    for s in (False,True):
        used=set()
        q=sorted((r for r in rows if r["strict"]==s and r["position"]),
                 key=lambda r:sha256(f'{r["seed"]}/{r["seat"]}'.encode()).digest())
        for r in q:
            if r["seed"] not in used:
                used.add(r["seed"])
                out.append(r)
            if len(used)==SAMPLE:
                break
    return out


def summary(rows,data):
    out={}
    for s in (False,True):
        q=[r for r in rows if r["strict"]==s]
        d=[r for r in data if r["strict"]==s]
        funnel=Counter()
        for r in q:
            funnel.update(r["funnel"])
        matched=[pair for r in d for pair in r["observed"]]
        comparable=[p for p in matched if all(x["status"]=="main" for x in p)]
        out[str(int(s))]=dict(source_games=len(q),funnel=dict(funnel),
            eligible_source_games=sum(r["funnel"].get("eligible_end",0)>0 for r in q),
            boards=len({r["seed"] for r in q if r["position"]}),
            immediate=sum(r["position"]["immediate"]>0 for r in q if r["position"]),
            sampled=len(d),matched=len(matched),comparable=len(comparable),
            next_point_options=[sum(bool(p[j]["point_actions"]) for p in comparable) for j in (0,1)],
            next_scores_higher=[sum(p[j]["score"]>p[1-j]["score"] for p in comparable) for j in (0,1)])
    return out


def pins():
    i,h=setup()
    return i,{**h,"road_project_census":digest(Path(__file__))}


def run(p,workers):
    i,h=pins()
    o=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
           seeds=SEEDS,pins=h,folds={},files={},scope="coverage and next-turn legality, not win rates")
    with ProcessPoolExecutor(workers,initializer=core.core.init,initargs=i) as pool:
        for f in SEEDS:
            rows=list(pool.map(trace,jobs(f),chunksize=2))
            o["files"][f+"_census"]=core.write_raw(p.with_suffix(f".{f}_census.gz"),rows)
            d=list(pool.map(label,select(rows),chunksize=1))
            o["files"][f+"_paired"]=core.write_raw(p.with_suffix(f".{f}_paired.gz"),d)
            o["folds"][f]=summary(rows,d)
            save(p,o)
            print(f,o["folds"][f],flush=True)


def audit(p):
    o=json.loads(p.read_bytes())
    i,h=pins()
    assert o["seeds"]==SEEDS and o["pins"]==h
    core.core.init(*i)
    def read(k):
        f=p.with_suffix(f".{k}.gz")
        assert digest(f)==o["files"][k]
        return json.loads(gzip.decompress(f.read_bytes()))
    seen,used=set(),set()
    checks=0
    for f,z in o["folds"].items():
        rows=read(f+"_census")
        ks=[tuple(r[k] for k in KEYS) for r in rows]
        assert ks==jobs(f) and not seen.intersection(k[0] for k in ks)
        seen.update(k[0] for k in ks)
        d=read(f+"_paired")
        assert summary(rows,d)==z
        for x,y in zip(select(rows),d,strict=True):
            assert {k:y[k] for k in x}==x and y["tapes"]==tapes(x,TAPES)
            assert not used.intersection(y["tapes"])
            used.update(y["tapes"])
            assert len(y["observed"])==TAPES and all(len(e)==2 for e in y["observed"])
        for s in (False,True):
            q=[r for r in d if r["strict"]==s]
            if q:
                assert label(q[0])==q[0]
            else:
                r=max((r for r in rows if r["strict"]==s),key=lambda a:a["funnel"].get("structural",0))
                assert trace(tuple(r[k] for k in KEYS))==r
            checks+=1
    d=dict(passed=True,exact_replays=checks,branches=2*len(used),report_sha256=digest(p))
    save(p.with_suffix(".audit.json"),d)
    print(d)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    ap.add_argument("--audit",action="store_true")
    a=ap.parse_args()
    if a.audit:
        audit(a.output)
    else:
        run(a.output,a.workers)
