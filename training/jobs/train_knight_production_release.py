"""Fit finite-bank pre-roll unblock decisions against a contingent post-roll control."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from board import TILES
from planning_economy_beam import access
from simulator import Action,COSTS,Game
from train_competing_project_rank import dice,memory,prior,sampled_future,source,write_raw
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_project_menu_rank import min_deficit

SEED=41247000
TAPES={"fit":5,"hold":8}
KNIGHT=Action("knight")
ROLL=Action("roll")


def receipt(v,number,blocked):
    demand=[[0]*5 for _ in range(4)]
    for t,n in enumerate(v.board.numbers):
        if n==number and t!=blocked:
            for q in TILES[t]:
                b=v.buildings[q]
                if b is not None:
                    demand[b[0]][v.board.resources[t]]+=b[1]
    for j in range(5):
        claims=[r[j] for r in demand if r[j]]
        if sum(claims)>v.bank[j]:
            for r in demand:
                r[j]=min(v.bank[j],r[j]) if len(claims)==1 else 0
    return demand[v.seat]


def capture(v,a,i):
    if (v.phase!="roll" or a not in (ROLL,KNIGHT) or KNIGHT not in v.actions or
            not 3<=v.scores[v.seat]<=7 or max(v.scores)>=9 or v.robber<0):
        return None
    j=v.seat
    n=v.board.numbers[v.robber]
    if not n or not any((b:=v.buildings[q]) is not None and b[0]==j for q in TILES[v.robber]):
        return None
    knights=list(v.knights_played)
    knights[j]+=1
    if Game.award(knights,3,v.army_award)!=v.army_award:
        return None
    targets=[]
    if (j,1) in v.buildings and v.buildings.count((j,2))<4:
        targets.append("city")
    if access(v.buildings,v.roads,j) and v.buildings.count((j,1))<5:
        targets.append("settlement")
    if not targets:
        return None
    old=receipt(v,n,v.robber)
    new=receipt(v,n,-1)
    if sum(new)<=sum(old):
        return None
    prog=[]
    for k in ("city","settlement"):
        h=lambda y: min_deficit([w+z for w,z in zip(v.hand,y,strict=True)],COSTS[k])
        prog.extend([float(k in targets and h(old)>0 and h(new)==0),
                     (h(old)-h(new))/3 if k in targets else 0])
    return dict(step=i,turn=v.turn,anchor=a.kind,number=n,blocked=v.robber,
                x=[1,v.scores[j]/10,max(v.scores)/10,sum(v.hand)/12,
                   (6-abs(7-n))/6,float(a==KNIGHT),v.knights_played[j]/5,
                   sum(v.development_sizes)/10,(sum(new)-sum(old))/4,*prog])


def trace(r,expected=None):
    s=source(*(r[k] for k in ("seed","order","seat","strict")))
    for i in range(20000):
        if s.game.winner is not None:
            if expected is None:
                return None,s
            break
        bot,v=s.decision()
        was=locked(bot)
        a=bot.choose(v)
        if v.seat==r["seat"] and not was and not locked(bot):
            p=capture(v,a,i)
            if p is not None:
                if expected is not None and p!=expected:
                    raise ValueError("Replay mismatch")
                return p,s
        s.advance(a)
    raise ValueError("Unfinished game or missing fork")


def collect(keys):
    r=dict(zip(("seed","order","seat","strict"),keys,strict=True))
    p,_=trace(r)
    return {**r,"position":p}


def branch(s,act,key,seat,mode,p):
    sim=deepcopy(s,memory(s))
    g=sim.game
    g.dice=dice(key ^ 0x43EA2)
    sampled_future(g,key ^ 0xA7194)
    g.validate(act)
    orig=g.turn
    sim.advance(act)
    forced=False
    moves=0
    focal_roll=g.previous_roll if act==ROLL else None
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),int(forced),moves,focal_roll]
        bot,v=sim.decision()
        was=locked(bot)
        m=bot.choose(v)
        if v.seat==seat and v.turn==orig:
            if (mode=="contingent" and not forced and not was and not locked(bot) and
                v.phase=="main" and v.offer is None and g.previous_roll!=7 and
                v.robber==p["blocked"] and max(v.scores)<9 and KNIGHT in v.actions and
                m.kind not in ("knight","city","settlement")):
                m=KNIGHT
                g.validate(m)
                forced=True
            moves+=m==KNIGHT
        sim.advance(m)
        if v.turn==orig and v.seat==seat and m==ROLL:
            focal_roll=g.previous_roll
    raise ValueError("Unfinished branch")


def label(args):
    r,n=args
    p,s=trace(r,r["position"])
    anchor=Action(p["anchor"])
    un=((r["seed"]*8+2*r["seat"]+r["strict"])*20000+p["step"])*16
    keys=list(range(un,un+n))
    modes=[(anchor,"anchor"),(KNIGHT,"pre"),(ROLL,"contingent")]
    return {**r,"keys":keys,"outcomes":[[branch(s,m,k,r["seat"],q,p) for m,q in modes] for k in keys]}


def fit(rows):
    x=np.asarray([r["position"]["x"] for r in rows])
    y=np.asarray([np.mean([[b[0]-a[0],c[0]-a[0]] for a,b,c in r["outcomes"]],axis=0) for r in rows])
    def solve(z):
        return np.linalg.solve(z.T@z+3*np.eye(z.shape[1]),z.T@y).tolist()
    return dict(nominal=solve(x[:,:8]),exact=solve(x))


def select(p,model,key):
    x=p["x"][:8] if key=="nominal" else p["x"]
    pr=np.asarray(x)@model[key]
    j=int(np.argmax(pr))
    return j+1 if pr[j]>=.035 else 0


def metrics(rows,model):
    out={}
    for strict in (False,True):
        c=Counter()
        for r in rows:
            if r["strict"]!=strict:
                continue
            c["menus"]+=1
            p=r["position"]
            picks=dict(anchor=0,pre=1,contingent=2,
                       nominal=select(p,model,"nominal"),exact=select(p,model,"exact"))
            c["rank_edits"]+=picks["exact"]!=0
            c["different"]+=picks["exact"]!=picks["nominal"]
            for triple in r["outcomes"]:
                c["games"]+=1
                for k,i in picks.items():
                    win,forced,plays,roll=triple[i]
                    c[k]+=win
                    c[k+"_forced"]+=forced
                    c[k+"_played"]+=bool(plays) or i==1 or (i==0 and p["anchor"]=="knight")
                    c[k+"_matching_roll"]+=roll==p["number"]
        out[str(int(strict))]=dict(c)
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--boards",type=int,default=48)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<=600 or a.boards%6:
        p.error("Use complete order blocks")
    docs=Path("docs")
    cat={k["id"]:k for k in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=prior.PIN:
        raise ValueError("Wrong champion")
    report=dict(seed=a.seed,boards=a.boards,coverage={},hashes={},passed=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins={k:sha256(z).hexdigest() for k,z in dict(champion=champ,graph=graph,
                      simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes()).items()})
    def raw(k,rows):
        report["hashes"][k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),rows)
    model=None
    with ProcessPoolExecutor(a.workers,initializer=prior.base.init,
                             initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for split,off in (("fit",0),("hold",2000)):
            jobs=[(a.seed+off+i,i%6,s,b) for i in range(a.boards) for s in range(4) for b in (False,True)]
            rows=list(pool.map(collect,jobs,chunksize=4))
            raw(split+".census",rows)
            groups=[[r for r in rows if r["strict"]==b and r["position"]] for b in (False,True)]
            report["coverage"][split]=list(map(len,groups))
            print(split,report["coverage"][split],flush=True)
            if min(map(len,groups))<12 or (split=="hold" and model is None):
                continue
            cap=24 if split=="fit" else 18
            selected=[g[i*len(g)//min(cap,len(g))] for g in groups for i in range(min(cap,len(g)))]
            labeled=list(pool.map(label,((r,TAPES[split]) for r in selected)))
            raw(split,labeled)
            if split=="fit":
                model=fit(labeled)
                path=a.output.with_suffix(".model.json")
                save(path,model)
                report["model_sha256"]=sha256(path.read_bytes()).hexdigest()
            report[split]=metrics(labeled,model)
            if split=="hold":
                report["passed"]=all(g["rank_edits"]>=4 and g["different"]>=4 and
                    g["exact"]>max(g[k] for k in ("anchor","pre","contingent","nominal"))
                    for g in report[split].values())
    save(a.output,report)
    print(report.get("hold",{}),report["passed"],flush=True)


if __name__=="__main__":
    main()
