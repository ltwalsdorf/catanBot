"""Compare a nominal road portfolio against an explicit adversarial board response."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
from board import TOUCHES, NEIGHBORS
from types import SimpleNamespace
from planning_economy_beam import access
from simulator import Action, available_road_sites, longest_road
import train_substitute_counter_rank as c

BAND=44047000
BOARDS=84
CAP={"fit":36,"hold":24}
ARMS=("incumbent","portfolio","survival")
FEATS=("turn","own_score","rival_score","hand","best","second","spread","count",
       "direct","max_contested","longest","prior","worst","mean","vulnerable")


def schedule(seed):
    return {k:[(seed+o+i,i%6,s,t) for i in range(BOARDS) for s in range(4) for t in (False,True)]
            for k,o in (("fit",0),("hold",2000))}


def expansions(v, action, current):
    p=v.seat
    edge=action.args[0]
    roads=list(v.roads)
    roads[edge]=p
    r=tuple(roads)
    direct=set(access(v.buildings,r,p))-current
    sites={s:0 for s in direct}
    # One more legal paid road, ranked as a conditional continuation, not a free road.
    for e in available_road_sites(v.buildings,r,p):
        roads[e]=p
        new=set(access(v.buildings,tuple(roads),p))-current
        roads[e]=None
        for site in new:
            sites.setdefault(site,1)
    return sites,r


def rates(v,site):
    pips=sum(6-abs(7-v.board.numbers[t]) for t in TOUCHES[site]
             if t!=v.robber and v.board.numbers[t])
    variety=len({v.board.resources[t] for t in TOUCHES[site] if v.board.resources[t] is not None})
    return pips+1.25*variety


def response_board(v,site,rival):
    b=list(v.buildings)
    if b[site] is not None or any(b[q] is not None for q in NEIGHBORS[site]):
        raise ValueError("Impossible hypothetical rival settlement")
    b[site]=(rival,1)
    return SimpleNamespace(seat=v.seat,buildings=tuple(b),roads=v.roads)


def survive(v,b,sites,responses):
    """Worst new-site value after one geometrically possible rival claim."""
    nominal=max((rates(v,q)-2.25*d for q,d in sites.items()),default=0.)
    scores=[nominal]
    hits=0
    for q,rival in responses:
        # A claim outside the neighborhood of any new site can still block
        # the one-edge path via an occupied junction; recompute access.
        w=response_board(v,q,rival)
        current=set(access(w.buildings,w.roads,w.seat))
        # The focal road is already built when the rival claims.
        remaining,_=expansions(w,b,current)
        actual=max((rates(v,t)-2.25*d for t,d in remaining.items() if t in sites),default=0.)
        scores.append(max(0.,actual))
        hits+=actual<nominal
    return min(scores),sum(scores)/len(scores),hits
def menu(bot,v,a,i):
    p=v.seat
    if (v.phase!="main" or v.offer is not None or a.kind!="road" or v.turn<8 or
            not 3<=v.scores[p]<=8 or max(v.scores)>=9 or v.roads.count(p)>12 or
            v.buildings.count((p,1))>=5):
        return None
    legal=[b for b in v.actions if b.kind=="road"]
    if len(legal)<3 or any(bot.score(v,b)>=100 for b in legal):
        return None
    current=set(access(v.buildings,v.roads,p))
    responses=sorted((site,q) for q in range(4) if q!=p for site in access(v.buildings,v.roads,q))
    opponent_sites={site for site,_ in responses}
    if not responses:
        return None
    positions={}
    priors={b:bot.score(v,b) for b in legal}
    max_rival=max(s for q,s in enumerate(v.scores) if q!=p)
    for b in legal:
        sites,roads=expansions(v,b,current)
        qualified=sorted(((rates(v,s)-2.25*depth-.8*(s in opponent_sites),-s,s,depth)
                          for s,depth in sites.items()),reverse=True)
        best=qualified[0][0] if qualified else 0.
        second=qualified[1][0] if len(qualified)>1 else 0.
        top=qualified[:2]
        length=longest_road(v.buildings,roads,p)
        worst,mean,hits=survive(v,b,sites,responses)
        raw=[v.turn/100,v.scores[p]/10,max_rival/10,sum(v.hand)/12,best/18,second/18,
             (best-second)/18,len(qualified)/10,sum(depth==0 for _,_,_,depth in qualified)/6,
             sum(s in opponent_sites for _,_,s,_ in top)/2,length/12,(priors[b]-priors[a])/18,worst/18,mean/18,hits/max(1,len(responses))]
        positions[b]=dict(action=[b.kind,b.args],x=raw,sites=[[s,depth] for _,_,s,depth in top],
                          solo=best,portfolio=second+.15*best,worst=worst,mean=mean,hits=hits)
    # Pure proposal comparison: each arm's preferred road is independently chosen.
    portfolio=max(legal,key=lambda b:(positions[b]["portfolio"],priors[b],-b.args[0]))
    survival=max(legal,key=lambda b:(positions[b]["worst"],positions[b]["mean"],priors[b],-b.args[0]))
    if len({a,portfolio,survival})!=3 or positions[survival]["worst"]<=positions[portfolio]["worst"]:
        return None
    return dict(step=i,turn=v.turn,seat=p,responses=len(responses),
                arms=[positions[b] for b in (a,portfolio,survival)])


def census(job):
    sim=c.source(*job)
    selected=None
    count=0
    for i in range(20000):
        if sim.game.winner is not None:
            return dict(job=job,selected=selected,count=count)
        b,v=sim.decision()
        prior=c.locked(b)
        a=b.choose(v)
        if v.seat==job[2] and not prior and not c.locked(b):
            m=menu(b,v,a,i)
            if m:
                count+=1
                tok=c.stable(job,i)
                if not selected or tok<selected["token"]:
                    selected=dict(step=i,token=tok,digest=c.stable(m))
        sim.advance(a)
    raise ValueError("Unfinished source game")


def plan(rows,cap):
    out=[]
    for strict in (False,True):
        pool=[z for z in rows if z["job"][3]==strict and z["selected"]]
        selected=[]
        for _ in range(min(cap,len(pool))):
            r=min(pool,key=lambda r:(sum(z["job"][0]==r["job"][0] for z in selected),
                                     sum(z["job"][2]==r["job"][2] for z in selected),r["selected"]["token"]))
            pool.remove(r)
            selected.append(dict(job=r["job"],**r["selected"]))
        out.extend(selected)
    return out


def branch(sim,memo,action,key,menu):
    s=deepcopy(sim,dict(memo))
    g=s.game
    g.dice=c.dice(key^0x9E3D12B9)
    c.sampled_future(g,key^0xAE83143E)
    p=menu["seat"]
    by_next=0
    settlement=[]
    s.advance(action)
    for _ in range(20000):
        if g.winner is not None:
            return dict(win=int(g.winner==p),turn=g.turn,built=by_next,sites=settlement)
        b,v=s.decision()
        a=b.choose(v)
        if v.seat==p and v.turn<=menu["turn"]+4 and a.kind=="settlement":
            by_next+=1
            settlement.append(a.args[0])
        s.advance(a)
    raise ValueError("Unfinished continuation")


def label(r):
    sim=c.source(*r["job"])
    for i in range(r["step"]+1):
        b,v=sim.decision()
        prior=c.locked(b)
        a=b.choose(v)
        if i<r["step"]:
            sim.advance(a)
    m=menu(b,v,a,i)
    if not m or prior or c.locked(b) or c.stable(m)!=r["digest"]:
        raise ValueError("Wrong frozen menu")
    actions=[Action(*c.freeze(a["action"])) for a in m["arms"]]
    for a in actions:
        sim.game.validate(a)
    keys=[int(c.stable("road-rival-response-v1",r["job"],i,j)[:15],16) for j in range(c.TAPES)]
    memo=c.memory(sim)
    return dict(row=r,menu=m,keys=keys,outcomes=[[branch(sim,memo,a,key,m) for a in actions] for key in keys])


def x(m,j):
    return [1.,*(a-b for a,b in zip(m["arms"][j]["x"],m["arms"][0]["x"],strict=True))]


def fit(rows):
    fit_x=[]
    fit_y=[]
    for r in rows:
        for j in (1,2):
            fit_x.append(x(r["menu"],j))
            fit_y.append(np.mean([t[j]["win"]-t[0]["win"] for t in r["outcomes"]]))
    z=np.asarray(fit_x)
    scale=np.maximum(.08,np.sqrt(np.mean(z*z,axis=0)))
    z=z/scale
    w=np.linalg.solve(z.T@z/len(z)+.35*np.eye(z.shape[1]),z.T@np.array(fit_y)/len(z))
    return dict(scale=scale.tolist(),coeff=w.tolist())


def decide(m,model):
    v=(np.array([x(m,j) for j in (1,2)])/model["scale"])@model["coeff"]
    j=int(np.argmax(v))
    return j+1 if v[j]>=.035 else 0


def measure(rows,model):
    results={}
    for r in rows:
        g=results.setdefault(str(r["row"]["job"][3]).lower(),{k:Counter() for k in (*ARMS,"rank")})
        m=r["menu"]
        for k,j in (dict(zip(ARMS,range(3)))|{"rank":decide(m,model)}).items():
            o=g[k]
            o["menus"]+=1
            o["edits"]+=j!=0
            o["survival_votes"]+=j==2
            sites={s for s,_ in m["arms"][j]["sites"]}
            for i,t in enumerate(r["outcomes"]):
                half=str(i//2+1)
                o["tapes"]+=1
                o["wins"]+=t[j]["win"]
                o["wins_"+half]+=t[j]["win"]
                o["settlements"]+=t[j]["built"]
                o["listed_site_builds"]+=sum(s in sites for s in t[j]["sites"])
    return results


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--seed",type=int,default=BAND)
    a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    docs=Path("docs")
    cat={x["id"]:x for x in json.loads((docs/"bots.json").read_text())}
    champ=(docs/cat[c.CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=c.PIN:
        raise ValueError("Wrong incumbent")
    jobs=schedule(a.seed)
    meta=dict(seed=a.seed,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
              champion=c.PIN,graph=sha256(graph).hexdigest(),source=sha256(Path(__file__).read_bytes()).hexdigest(),
              simulator=sha256(Path("simulator.py").read_bytes()).hexdigest(),schedule=c.stable(jobs),
              features=FEATS,tapes=c.TAPES)
    raw,picks,labels,hashes={},{},{},{}
    model=None
    with ProcessPoolExecutor(a.workers,initializer=c.init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for k,v in jobs.items():
            raw[k]=[]
            for i,r in enumerate(pool.map(census,v,chunksize=2),1):
                raw[k].append(r)
                if i%88==0:
                    print(k,"census",i,len(v),flush=True)
            picks[k]=plan(raw[k],CAP[k])
        for k,v in (("census",raw),("plan",picks)):
            hashes[k]=c.write_raw(a.output.with_suffix(f".{k}.json.gz"),v)
        counts={k:{str(b).lower():sum(r["job"][3]==b for r in v) for b in (False,True)} for k,v in picks.items()}
        enough=all(min(g.values())>=8 for g in counts.values())
        print("frozen support",counts,enough,flush=True)
        if enough:
            for k in ("fit","hold"):
                labels[k]=[]
                for i,r in enumerate(pool.map(label,picks[k]),1):
                    labels[k].append(r)
                    if i%12==0:
                        print(k,"labels",i,len(picks[k]),flush=True)
                hashes[k]=c.write_raw(a.output.with_suffix(f".{k}.json.gz"),labels[k])
                if k=="fit":
                    model=fit(labels[k])
                    f=a.output.with_suffix(".model.json")
                    c.save(f,model)
                    hashes["model"]=sha256(f.read_bytes()).hexdigest()
                    print("model frozen",hashes["model"],flush=True)
    held=measure(labels.get("hold",[]),model)
    passed=enough and all(g["rank"]["edits"]>=4 and g["rank"]["wins"]>
             max(g[k]["wins"] for k in ARMS) and all(g["rank"]["wins_"+h]>=g["incumbent"]["wins_"+h]
             for h in ("1","2")) for g in held.values())
    report=dict(meta=meta,counts=counts,hashes=hashes,supported=enough,held=held,diagnostic_pass=passed,
                branches=3*c.TAPES*sum(map(len,labels.values())))
    c.save(a.output,report)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
