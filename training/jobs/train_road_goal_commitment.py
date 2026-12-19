"""Fit a target commitment for an already selected paid road."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output


from board import TOUCHES,settlement_site_open
from planning_certified_finish import award_after
from planning_road_frontier import append_edge,reachable
from planning_v2 import production
from simulator import bank_rate
from train_midgame_economy_router import fit,assign,shuffle_controls
from train_opening_economy_router import portfolio
from train_competing_project_rank import dice,prior,source,write_raw
from train_expert_disagreement import locked
from train_planning_v2 import save

SEED=41947000
ARMS=("anchor","port","production")


def eligible(v,a):
    return (v.phase=="main" and a.kind=="road" and v.offer is None
            and max(v.scores)<8 and not any(b.kind in ("city","settlement") for b in v.actions))


def choices(bot,v,a):
    p=v.seat
    base=bot.score(v,a)
    if base>=100:
        return []
    def roads(x):
        return append_edge(v.roads,x.args[0],p)
    title=award_after(v.buildings,roads(a),v.road_award)
    out=[]
    for x in v.actions:
        if x.kind!="road" or x==a:
            continue
        z=bot.score(v,x)
        if base-4<=z<100 and award_after(v.buildings,roads(x),v.road_award)==title:
            out.append((x,z,dict(reachable(v.buildings,roads(x),p,2))))
    return out


def proposals(bot,v,a):
    p=v.seat
    anchor=append_edge(v.roads,a.args[0],p)
    old=dict(reachable(v.buildings,anchor,p,2))
    current=[bank_rate(v.board.ports,v.buildings,p,k) for k in range(5)]
    prod=production(v.board,v.buildings,v.robber)[p]
    ports={}
    for u,w,k in v.board.ports:
        benefit=(sum((current[r]-3)*max(0,prod[r]) for r in range(5) if current[r]>3)
                 if k is None else max(0,current[k]-2)*prod[k])
        for site in (u,w):
            ports[site]=max(benefit,ports.get(site,0))
    arms=[[],[]]
    for x,z,sites in choices(bot,v,a):
        for site,d in sites.items():
            # The exact target must be closer than after building the anchor.
            if d>1 or d>=old.get(site,3):
                continue
            quality=sum((6-abs(7-v.board.numbers[t]))/(1+6*prod[v.board.resources[t]])
                        for t in TOUCHES[site] if v.board.numbers[t] and t!=v.robber)
            benefit=ports.get(site,0.)
            if benefit>0:
                arms[0].append((benefit/(1+d),quality,z,-d,site,x.args[0],x))
            if quality>0:
                arms[1].append((quality/(1+d),benefit,z,-d,site,x.args[0],x))
    return [max(q) if q else None for q in arms]


def follow(bot,v,a,site):
    if not settlement_site_open(v.buildings,site):
        return a
    anchor=append_edge(v.roads,a.args[0],v.seat)
    d=dict(reachable(v.buildings,anchor,v.seat,2)).get(site,3)
    out=[(sites[site],-z,b.args[0],b) for b,z,sites in choices(bot,v,a)
         if site in sites and sites[site]<min(d,2)]
    return min(out)[-1] if out else a


def play(r,k):
    s=source(*(r[j] for j in ("seed","order","seat","strict")))
    g=s.game
    p=r["seat"]
    g.dice=dice((r["seed"]*8+p*2+r["strict"])^0x96FF)
    trigger=x=site=None
    edits=0
    built=[False,False]
    ports=False
    for step in range(20000):
        if g.winner is not None:
            return dict(x=x,trigger=trigger,win=int(g.winner==p),edits=edits,turn=g.turn,
                        built=built,ports=ports)
        bot,v=s.decision()
        was=locked(bot)
        a=bot.choose(v)
        if v.seat==p:
            if eligible(v,a) and not was and not locked(bot):
                b=a
                if trigger is None and v.turn<52:
                    q=proposals(bot,v,a)
                    if any(q):
                        x=[*portfolio(v),v.turn/35,max(v.scores)/8,v.scores[p]/8]
                        x.extend(y for plan in q for y in ([1,plan[0]/6,plan[1]/6,1+plan[3]]
                                                          if plan else [0,0,0,0]))
                        trigger=[v.turn,step,a.args[0],*[plan[4] if plan else None for plan in q]]
                        if k and q[k-1]:
                            site=q[k-1][4]
                            b=q[k-1][-1]
                elif site is not None and v.turn<trigger[0]+8:
                    b=follow(bot,v,a,site)
                if b!=a:
                    g.validate(b)
                    edits+=1
                    a=b
            if trigger is not None and a.kind=="settlement" and v.turn<trigger[0]+12:
                built=[y or a.args[0]==t for y,t in zip(built,trigger[3:],strict=True)]
                new=list(v.buildings)
                new[a.args[0]]=(p,1)
                ports|=any(bank_rate(v.board.ports,new,p,r)<bank_rate(v.board.ports,v.buildings,p,r)
                           for r in range(5))
        s.advance(a)
    raise ValueError("Unfinished complete game")


def match(keys):
    r=dict(zip(("seed","order","seat","strict"),keys,strict=True))
    arms=[play(r,k) for k in range(len(ARMS))]
    if any((pos["x"],pos["trigger"])!=(arms[0]["x"],arms[0]["trigger"]) for pos in arms):
        raise ValueError("Portfolio decisions preceded the shared paid-road trigger")
    return {**r,"x":arms[0]["x"],"trigger":arms[0]["trigger"],
            "outcomes":[[p["win"],p["edits"],p["turn"]] for p in arms],
            "construction":[[*p["built"],p["ports"]] for p in arms]}


def metrics(rows,model):
    out={}
    fitted=assign(rows,model)
    shuffled=list(shuffle_controls(rows,fitted))
    for strict in (False,True):
        c=Counter()
        for r,chosen in zip(rows,fitted,strict=True):
            if r["strict"]!=strict:
                continue
            picks=dict(anchor=0,port=1,production=2,constant=model["constant"] if r["trigger"] is not None else 0,router=chosen)
            c["games"]+=1
            c["triggered"]+=r["trigger"] is not None
            c["router_assignments"]+=chosen!=0
            c["different"]+=chosen!=picks["constant"]
            for k,j in picks.items():
                w,e,t=r["outcomes"][j]
                c[k]+=w
                c[k+"_moves"]+=e
                c[k+"_edited_games"]+=bool(e)
                c[k+"_turns"]+=t
                for label,flag in zip(("port_target","production_target","port_upgrade"),
                                       r["construction"][j],strict=True):
                    c[k+"_"+label]+=flag
        perm_wins=[sum(r["outcomes"][j][0] for r,j in zip(rows,p,strict=True)
                       if r["strict"]==strict) for p in shuffled]
        c["shuffled_mean"]=sum(perm_wins)/len(perm_wins)
        c["shuffled_95pct"]=sorted(perm_wins)[int(.95*len(perm_wins))]
        out[str(int(strict))]=dict(c)
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--fit-boards",type=int,default=48)
    p.add_argument("--hold-boards",type=int,default=72)
    a=p.parse_args()
    if any(not 0<n<=600 or n%6 for n in (a.fit_boards,a.hold_boards)):
        p.error("Use disjoint whole order blocks")
    docs=Path("docs")
    catalog={k["id"]:k for k in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/catalog[k]["path"]).read_bytes() for k in (prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=prior.PIN:
        raise ValueError("Wrong champion")
    report=dict(seed=a.seed,boards={"fit":a.fit_boards,"hold":a.hold_boards},hashes={},passed=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins={k:sha256(z).hexdigest() for k,z in dict(champion=champ,graph=graph,
                      simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes()).items()})
    with ProcessPoolExecutor(a.workers,initializer=prior.base.init,
                             initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for split,off in (("fit",0),("hold",2000)):
            n=report["boards"][split]
            jobs=[(a.seed+off+i,i%6,s,b) for i in range(n) for s in range(4) for b in (False,True)]
            rows=list(pool.map(match,jobs,chunksize=3))
            report["hashes"][split]=write_raw(a.output.with_suffix(f".{split}.json.gz"),rows)
            if split=="fit":
                m=fit(rows)
                path=a.output.with_suffix(".model.json")
                save(path,m)
                report["model_sha256"]=sha256(path.read_bytes()).hexdigest()
            report[split]=metrics(rows,m)
            print(split,report[split],flush=True)
            if split=="hold":
                report["passed"]=all(d["router_edited_games"]>=12 and d["different"]>=12 and
                    d["router"]>=max(d[k] for k in ("anchor","constant","port","production","shuffled_95pct"))+
                                  .015*d["games"] for d in report[split].values())
    save(a.output,report)


if __name__=="__main__":
    main()
