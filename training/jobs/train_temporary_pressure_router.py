"""Fit a temporary strategy router comparing calendar and visible-pressure reviews."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from planning_v2 import production
from train_competing_project_rank import dice,prior,source,write_raw
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_midgame_economy_router import fit,assign,shuffle_controls
from train_opening_economy_router import portfolio
from train_warm_policy import compatible,switch
import train_discard_horizon as core

SEED=43047000
PREDECESSOR="planning-winning-offer-55"
ARMS=("anchor","calendar","pressure")
FIELDS=("windows","pressure_windows","parameter_turns","restore_events")
WINDOW=8
BUDGET=4
_CONTROL=_OLD=None


def initialize(root,champ,graph,old):
    global _CONTROL,_OLD
    _CONTROL,_OLD=champ,old
    prior.base.init(root,champ,graph)


def race(v):
    # The focal seat's own score can legitimately include its own hidden VP.
    q=max((j for j,s in enumerate(v.scores) if j!=v.seat),
          key=lambda j:(v.scores[j],v.hand_sizes[j],-((j-v.seat)%4)))
    production_now=production(v.board,v.buildings,v.robber)
    return (v.scores[q]-v.scores[v.seat],sum(production_now[q])-sum(production_now[v.seat]),
            v.hand_sizes[q]-v.hand_sizes[v.seat])


def warranted(gap,production_gap,hand_gap):
    return gap>=1 and (production_gap>=0 or hand_gap>=2)


def wants(k,index,used,under_pressure):
    if index<0 or index>=WINDOW or used>=BUDGET:
        return False
    return (k==1 and index<BUDGET) or (k==2 and under_pressure)


def review(v,p,last):
    return v.seat==p and v.phase=="roll" and v.offer is None and v.turn>=20 and v.turn!=last


def play(r,k):
    p=r["seat"]
    s=source(*(r[j] for j in ("seed","order","seat","strict")))
    g=s.game
    g.dice=dice((r["seed"]*8+p*2+r["strict"])^0xC411)
    ctrl,old=[core.policy(0,p,q) for q in (_CONTROL,_OLD)] if k else (None,None)
    current=False
    x=trigger=None
    count=Counter()
    trace=sha256()
    index=-1
    last_review=None
    for i in range(20000):
        if g.winner is not None:
            return dict(x=x,trigger=trigger,win=int(g.winner==p),edits=count["parameter_turns"],turn=g.turn,
                        stats=[count[j] for j in FIELDS],trace=trace.hexdigest())
        bot,v=s.decision()
        if review(v,p,last_review):
            last_review=v.turn
            gap,dprod,dh=race(v)
            if trigger is None:
                trigger=[v.turn,i,p]
                x=[*portfolio(v),v.turn/60,v.scores[p]/10,max(v.scores)/10,gap/4,dprod,dh/6]
            index+=1
            if index<WINDOW:
                count["windows"]+=1
            pressure=warranted(gap,dprod,dh)
            count["pressure_windows"]+=pressure and index<WINDOW
            if not locked(bot):
                use=wants(k,index,count["parameter_turns"],pressure) and max(v.scores)<9
                if use!=current:
                    switch(bot,old if use else ctrl)
                    count["restore_events"]+=not use
                    current=use
            if current:
                count["parameter_turns"]+=1
        a=bot.choose(v)
        trace.update(repr((v.seat,a)).encode())
        s.advance(a)
    raise ValueError("Unfinished complete game")


def match(keys):
    r=dict(zip(("seed","order","seat","strict"),keys,strict=True))
    arms=[play(r,k) for k in range(len(ARMS))]
    if any((q["x"],q["trigger"])!=(arms[0]["x"],arms[0]["trigger"]) for q in arms):
        raise ValueError("Action altered before its shared prefix")
    return {**r,"x":arms[0]["x"],"trigger":arms[0]["trigger"],
            "outcomes":[[q["win"],q["edits"],q["turn"]] for q in arms],
            "stats":[q["stats"] for q in arms],"traces":[q["trace"] for q in arms]}


def metrics(rows,model):
    out={}
    fitted=assign(rows,model)
    shuffled=list(shuffle_controls(rows,fitted))
    for strict in (False,True):
        c=Counter()
        for r,chosen in zip(rows,fitted,strict=True):
            if r["strict"]!=strict:
                continue
            picks=dict(anchor=0,calendar=1,pressure=2,constant=model["constant"] if r["trigger"] is not None else 0,router=chosen)
            c["games"]+=1
            c["triggered"]+=r["trigger"] is not None
            c["router_assignments"]+=chosen!=0
            c["different"]+=r["traces"][chosen]!=r["traces"][picks["constant"]]
            for k,j in picks.items():
                w,e,t=r["outcomes"][j]
                changed=r["traces"][j]!=r["traces"][0]
                c[k]+=w
                c[k+"_moves"]+=e
                c[k+"_changed_games"]+=changed
                c[k+"_turns"]+=t
                for field,value in zip(FIELDS,r["stats"][j],strict=True):
                    c[k+"_"+field]+=value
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
    champ,graph,old=[(docs/catalog[k]["path"]).read_bytes() for k in (prior.CONTROL,"graph-imitation",PREDECESSOR)]
    if not compatible(json.loads(champ),json.loads(old)):
        raise ValueError("Incompatible parameter-only switch")
    if sha256(champ).hexdigest()!=prior.PIN:
        raise ValueError("Wrong champion")
    report=dict(seed=a.seed,boards={"fit":a.fit_boards,"hold":a.hold_boards},arms=ARMS,hashes={},passed=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins={k:sha256(z).hexdigest() for k,z in dict(champion=champ,graph=graph,predecessor=old,
                      simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes()).items()})
    with ProcessPoolExecutor(a.workers,initializer=initialize,
                             initargs=(str(docs/"runtime"),json.loads(champ),graph,json.loads(old))) as pool:
        for split,off in (("fit",0),("hold",2000)):
            n=report["boards"][split]
            jobs=[(a.seed+off+i,i%6,s,b) for i in range(n) for s in range(4) for b in (False,True)]
            rows=list(pool.map(match,jobs,chunksize=3))
            report["hashes"][split]=write_raw(a.output.with_suffix(f".{split}.json.gz"),rows)
            if split=="fit":
                support={str(int(b)):sum(r["trigger"] is not None for r in rows if r["strict"]==b)
                         for b in (False,True)}
                report["fit_support"]=support
                if min(support.values())<20:
                    report["decision"]="Insufficient fit support for learned or held evaluation"
                    break
                m=fit(rows)
                path=a.output.with_suffix(".model.json")
                save(path,m)
                report["model_sha256"]=sha256(path.read_bytes()).hexdigest()
            report[split]=metrics(rows,m)
            print(split,{b:{k:d[k] for k in ("games","triggered",*ARMS,"router","router_changed_games")}
                         for b,d in report[split].items()},flush=True)
            if split=="hold":
                report["passed"]=all(d["router_changed_games"]>=12 and d["different"]>=12 and
                    d["router"]>=max(d[k] for k in ("anchor","constant","calendar","pressure","shuffled_95pct"))+
                                  .015*d["games"] for d in report[split].values())
    save(a.output,report)


if __name__=="__main__":
    main()
