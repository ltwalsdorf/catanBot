"""Learn when to turn a Road Building card into a funded new settlement."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from board import TOUCHES
from planning_economy_beam import access
from planning_settlement_race import accessible_rivals
from simulator import Action,COSTS,covers,available_road_sites,bank_rate
from train_competing_project_rank import dice,memory,prior,sampled_future,source,write_raw
from train_expert_disagreement import locked
from train_planning_v2 import save

SEED=41647000
TAPES={"fit":5,"hold":8}


def install(roads,e,seat):
    r=list(roads)
    r[e]=seat
    return tuple(r)


def site_info(v,r,site):
    y=sum(6-abs(7-v.board.numbers[t]) for t in TOUCHES[site] if
          v.board.numbers[t] and t!=v.robber)
    rs=accessible_rivals(v,site)
    b=list(v.buildings)
    b[site]=(v.seat,1)
    port=sum(bank_rate(v.board.ports,v.buildings,v.seat,k)-
             bank_rate(v.board.ports,b,v.seat,k) for k in range(5))
    reach=len(access(tuple(b),r,v.seat))
    return y,len(rs),port,reach


def pack(a):
    return [a.kind,list(a.args)]


def capture(v,a,step,free):
    j=v.seat
    if (free not in (1,2) or v.phase!="free_road" or a.kind!="road"
            or not 3<=v.scores[j]<=7 or max(v.scores)>=9
            or v.roads.count(j)>15-free or v.buildings.count((j,1))>=5
            or not covers(v.hand,COSTS["settlement"])):
        return None
    old=set(access(v.buildings,v.roads,j))
    choices=[]
    for m in v.actions:
        if m.kind!="road" or m==a:
            continue
        e=m.args[0]
        after=install(v.roads,e,j)
        for f in ([-1] if free==1 else available_road_sites(v.buildings,after,j)):
            r=after if f==-1 else install(after,f,j)
            for site in set(access(v.buildings,r,j))-old:
                info=site_info(v,r,site)
                choices.append((e,f,site,*info))
    if not choices:
        return None
    nominal=max(choices,key=lambda q:(q[3],q[5],q[6],-q[2],-q[0],-q[1]))
    full=max(choices,key=lambda q:(q[3]+min(q[4],1)+q[5]/2,q[6],q[3],-q[2],-q[0],-q[1]))
    def seq(q):
        return [*[pack(Action("road",(e,))) for e in q[:2] if e>=0],pack(Action("settlement",(q[2],)))]
    return dict(step=step,turn=v.turn,free=free,anchor=pack(a),plans=[seq(nominal),seq(full)],
                x=[1,v.scores[j]/10,max(v.scores)/10,len(old)/10,sum(v.hand)/12,nominal[3]/15,
                   (full[3]-nominal[3])/15,nominal[4]/3,full[4]/3,
                   nominal[5]/5,full[5]/5,(full[6]-nominal[6])/10])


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
            p=capture(v,a,i,s.game.free_roads)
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


def branch(s,seq,key,seat):
    sim=deepcopy(s,memory(s))
    g=sim.game
    g.dice=dice(key ^ 0x269B8)
    sampled_future(g,key ^ 0x409A7)
    start=g.turn
    built=False
    for m in seq:
        assert g.winner is None and g.actor==seat and g.turn==start
        g.validate(m)
        sim.advance(m)
        built|=m.kind=="settlement"
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),int(built),g.turn]
        bot,v=sim.decision()
        m=bot.choose(v)
        if v.seat==seat and v.turn==start and m.kind=="settlement":
            built=True
        sim.advance(m)
    raise ValueError("Unfinished branch")


def label(args):
    r,n=args
    p,s=trace(r,r["position"])
    unpack=lambda m:Action(m[0],tuple(m[1]))
    plans=[[unpack(m) for m in q] for q in p["plans"]]
    un=((r["seed"]*8+2*r["seat"]+r["strict"])*20000+p["step"])*16
    keys=list(range(un,un+n))
    return {**r,"keys":keys,"outcomes":[[branch(s,seq,k,r["seat"]) for seq in
              ([unpack(p["anchor"])],*plans)] for k in keys]}


def fit(rows):
    x=np.asarray([r["position"]["x"] for r in rows])
    y=np.asarray([np.mean([[b[0]-a[0],c[0]-a[0]] for a,b,c in r["outcomes"]],axis=0) for r in rows])
    return np.linalg.solve(x.T@x+3*np.eye(x.shape[1]),x.T@y).tolist()


def metrics(rows,model):
    out={}
    for strict in (False,True):
        c=Counter()
        for r in rows:
            if strict!=r["strict"]:
                continue
            c["menus"]+=1
            p=r["position"]
            pred=np.asarray(p["x"])@model
            ix=int(np.argmax(pred))
            picks=dict(anchor=0,nominal=1,full=2,rank=ix+1 if pred[ix]>=.035 else 0)
            c["rank_edits"]+=picks["rank"]!=0
            c["different"]+=p["plans"][0]!=p["plans"][1]
            for tape in r["outcomes"]:
                c["games"]+=1
                for k,j in picks.items():
                    win,built,_=tape[j]
                    c[k]+=win
                    c[k+"_built"]+=built
        out[str(int(strict))]=dict(c)
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--boards",type=int,default=120)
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
                    g["rank"]>max(g[k] for k in ("anchor","nominal","full"))
                    for g in report[split].values())
    save(a.output,report)
    print(report.get("hold",{}),report["passed"],flush=True)


if __name__=="__main__":
    main()
