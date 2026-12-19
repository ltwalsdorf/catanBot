"""Compare complete, competing city and settlement plans involving a maritime trade."""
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
from planning_certified_finish import initial
from planning_economy_beam import access
from planning_settlement_race import accessible_rivals
from simulator import Action,COSTS,covers
from train_competing_project_rank import dice,memory,prior,sampled_future,source,write_raw
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_project_menu_rank import min_deficit,pay

SEED=41347000
TAPES={"fit":5,"hold":8}
KINDS=("city","settlement")


def packed(a):
    return [a.kind,list(a.args)]


def plan(bot,v,kind,targets,root,exchanges):
    if not targets:
        return None
    # Highest live-policy site for this build kind; resource cost is the same across sites.
    target=max(targets,key=lambda a:(bot.score(v,a),a.args))
    recipe=COSTS[kind]
    opts=[]
    for bank,node in exchanges:
        if not covers(node.hand,recipe):
            continue
        residue=tuple(h-c for h,c in zip(node.hand,recipe,strict=True))
        other=COSTS[KINDS[1-KINDS.index(kind)]]
        rgap=min_deficit(residue,other)
        bscore=bot.score(v,bank) if bank is not None else 0
        mode=int(bank is not None)
        opts.append(((mode,-sum(residue),rgap,-bscore,bank.args if bank else ()),bank,residue,rgap))
    if not opts:
        return None
    key,bank,residue,rgap=min(opts)
    return dict(actions=[packed(a) for a in (bank,target) if a is not None],
                residue=list(residue),other_gap=rgap)


def capture(bot,v,a,step):
    if (v.phase!="main" or v.offer is not None or a.kind not in ("bank",*KINDS)
            or not 3<=v.scores[v.seat]<=7 or max(v.scores)>=9 or bot.score(v,a)>=100):
        return None
    j=v.seat
    sites=([] if v.buildings.count((j,2))>=4 else
           [Action("city",(q,)) for q,b in enumerate(v.buildings) if b==(j,1)])
    towns=([] if v.buildings.count((j,1))>=5 else
           [Action("settlement",(q,)) for q in access(v.buildings,v.roads,j)])
    if not sites or not towns:
        return None
    root=initial(v)
    exchanges=[(None,root)]+[(m,pay(v,root,m)) for m in v.actions if m.kind=="bank"]
    plans=[plan(bot,v,k,t,root,exchanges) for k,t in zip(KINDS,(sites,towns),strict=True)]
    if any(p is None for p in plans):
        return None
    city,town=plans
    cseq,tseq=[p["actions"] for p in plans]
    if cseq[0]==tseq[0] or max(len(cseq),len(tseq))<2:
        return None
    # At least one plan matches the focal's intended first move. This excludes unrelated forks.
    if packed(a) not in (cseq[0],tseq[0]):
        return None
    cs,ts=cseq[-1][1][0],tseq[-1][1][0]
    rivals=accessible_rivals(v,ts)
    def yield_at(site):
        return sum((6-abs(7-v.board.numbers[t])) for t in TOUCHES[site] if
                   v.board.numbers[t] and t!=v.robber)/15
    return dict(step=step,turn=v.turn,anchor=packed(a),plans=plans,
                x=[1,v.scores[j]/10,max(v.scores)/10,sum(v.hand)/12,
                   float(packed(a)==cseq[0]),len(cseq)-len(tseq),
                   (sum(city["residue"])-sum(town["residue"]))/4,
                   (city["other_gap"]-town["other_gap"])/4,yield_at(cs),yield_at(ts),
                   len(rivals)/3,max((v.hand_sizes[r] for r in rivals),default=0)/12])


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
            p=capture(bot,v,a,i)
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


def branch(s,seq,key,seat,goals):
    sim=deepcopy(s,memory(s))
    g=sim.game
    g.dice=dice(key ^ 0x661A7)
    sampled_future(g,key ^ 0xD961B)
    origin=g.turn
    built=0
    for m in seq:
        assert g.actor==seat and g.turn==origin and g.winner is None
        g.validate(m)
        sim.advance(m)
        if m in goals:
            built=goals.index(m)+1
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),built,g.turn]
        bot,v=sim.decision()
        m=bot.choose(v)
        if not built and m in goals and v.seat==seat and v.turn==origin:
            built=goals.index(m)+1
        sim.advance(m)
    raise ValueError("Unfinished branch")


def label(args):
    r,n=args
    p,s=trace(r,r["position"])
    unpack=lambda m: Action(m[0],tuple(m[1]))
    plans=[[unpack(a) for a in q["actions"]] for q in p["plans"]]
    goals=[q[-1] for q in plans]
    un=((r["seed"]*8+2*r["seat"]+r["strict"])*20000+p["step"])*16
    keys=list(range(un,un+n))
    return {**r,"keys":keys,"outcomes":[[branch(s,seq,k,r["seat"],goals) for seq in
              ([unpack(p["anchor"])],*plans)] for k in keys]}


def fit(rows):
    x=np.asarray([r["position"]["x"] for r in rows])
    y=np.asarray([np.mean([[b[0]-a[0],c[0]-a[0]] for a,b,c in r["outcomes"]],axis=0) for r in rows])
    def solve(z):
        return np.linalg.solve(z.T@z+3*np.eye(z.shape[1]),z.T@y).tolist()
    return dict(economy=solve(x[:,:10]),contest=solve(x))


def select(p,model,key):
    x=p["x"][:10] if key=="economy" else p["x"]
    z=np.asarray(x)@model[key]
    j=int(np.argmax(z))
    return j+1 if z[j]>=.035 else 0


def metrics(rows,model):
    out={}
    for strict in (False,True):
        c=Counter()
        for r in rows:
            if r["strict"]!=strict:
                continue
            c["menus"]+=1
            p=r["position"]
            picks=dict(anchor=0,city=1,settlement=2,economy=select(p,model,"economy"),
                       contest=select(p,model,"contest"))
            c["rank_edits"]+=picks["contest"]!=0
            c["different"]+=picks["contest"]!=picks["economy"]
            c["contested_menus"]+=p["x"][-2]>0
            for triple in r["outcomes"]:
                c["games"]+=1
                for k,i in picks.items():
                    win,built,_=triple[i]
                    c[k]+=win
                    c[k+"_city"]+=built==1
                    c[k+"_settlement"]+=built==2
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
                    g["contest"]>max(g[k] for k in ("anchor","city","settlement","economy"))
                    for g in report[split].values())
    save(a.output,report)
    print(report.get("hold",{}),report["passed"],flush=True)


if __name__=="__main__":
    main()
