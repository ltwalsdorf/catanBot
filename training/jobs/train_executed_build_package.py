"""Evaluate executed two-action nonwinning build packages vs first action only."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output


from planning_certified_finish import advance,initial,score,steps
from planning_v2 import production
from simulator import bank_rate
from train_competing_project_rank import dice,prior,source,write_raw
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_midgame_economy_router import fit,assign,shuffle_controls
from train_opening_economy_router import portfolio

SEED=42447000
ARMS=("anchor","first_only","commit")
POINT=("settlement","city")
PAID=("bank","road")
OTHER=("bank","road","buy","end")


def package(bot,v,a):
    if (v.phase!="main" or v.offer is not None or max(v.scores)>=9 or a.kind not in OTHER
            or not 2<=v.scores[v.seat]<=7 or any(m.kind in POINT for m in v.actions)):
        return None
    p=v.seat
    base=bot.score(v,a)
    if base>=100:
        return None
    root=initial(v)
    best=[]
    # Legal two-action plans only. For the chosen first action neither
    # active seat nor dice can change before the planned paid build.
    for m in v.actions:
        if m.kind not in PAID or not base-6<=bot.score(v,m)<100:
            continue
        mid=advance(root,p,v.board,m)
        if mid.road_holder!=root.road_holder:
            continue
        for tail in steps(mid,p,v.board,bank=False):
            if tail.kind not in POINT:
                continue
            out=advance(mid,p,v.board,tail)
            if out.road_holder!=root.road_holder or score(out,p)!=score(root,p)+1:
                continue
            rate=sum(production(v.board,out.buildings,v.robber)[p])
            ports=sum(4-bank_rate(v.board.ports,out.buildings,p,r) for r in range(5))
            utility=rate+.045*sum(out.hand)+.035*ports
            best.append((utility,bot.score(v,m),m.kind,m.args,tail.kind,tail.args,m,tail,out))
    if not best:
        return None
    return max(best,key=lambda z:z[:6])[-3:]


def play(r,k):
    s=source(*(r[j] for j in ("seed","order","seat","strict")))
    g=s.game
    p=r["seat"]
    g.dice=dice((r["seed"]*8+p*2+r["strict"])^0x5FF1)
    x=trigger=tail=None
    counted=0
    accepted=0
    edited=0
    attempt_turn=None
    for i in range(20000):
        if g.winner is not None:
            if tail is not None:
                raise ValueError("A non-winning first move ended the game")
            return dict(x=x,trigger=trigger,win=int(g.winner==p),edits=edited,
                        turn=g.turn,counts=[counted,accepted])
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if tail is not None:
            if v.seat!=p or v.turn!=attempt_turn or tail not in v.actions:
                raise ValueError("Deterministic package failed live legality")
            if not guard and not locked(bot):
                edited+=tail!=a
                a=tail
            accepted+=a==tail
            tail=None
        elif (v.seat==p and not guard and not locked(bot) and v.turn<52 and v.turn!=attempt_turn
                and (trigger is None or (k and v.turn<trigger[0]+20))):
            plan=package(bot,v,a)
            if plan:
                first,second,end=plan
                if trigger is None:
                    trigger=[v.turn,i,a.kind,first.kind,second.kind,first.args,second.args]
                    x=[*portfolio(v),v.turn/50,max(v.scores)/9,v.scores[p]/9,
                       len(v.actions)/25,sum(end.hand)/12,float(first.kind=="bank"),
                       float(second.kind=="city"),float(a==first)]
                if k:
                    g.validate(first)
                    counted+=1
                    attempt_turn=v.turn
                    edited+=first!=a
                    a=first
                    if k==2:
                        tail=second
        s.advance(a)
    raise ValueError("Unfinished complete game")


def match(keys):
    r=dict(zip(("seed","order","seat","strict"),keys,strict=True))
    arms=[play(r,k) for k in range(len(ARMS))]
    if any((q["x"],q["trigger"])!=(arms[0]["x"],arms[0]["trigger"]) for q in arms):
        raise ValueError("Action altered before its shared prefix")
    return {**r,"x":arms[0]["x"],"trigger":arms[0]["trigger"],
            "outcomes":[[q["win"],q["edits"],q["turn"]] for q in arms],
            "counts":[q["counts"] for q in arms]}


def metrics(rows,model):
    out={}
    fitted=assign(rows,model)
    shuffled=list(shuffle_controls(rows,fitted))
    for strict in (False,True):
        c=Counter()
        for r,chosen in zip(rows,fitted,strict=True):
            if r["strict"]!=strict:
                continue
            picks=dict(anchor=0,first_only=1,commit=2,constant=model["constant"] if r["trigger"] is not None else 0,router=chosen)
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
                c[k+"_attempted"]+=r["counts"][j][0]
                c[k+"_completed"]+=r["counts"][j][1]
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
                    d["router"]>=max(d[k] for k in ("anchor","constant","first_only","commit","shuffled_95pct"))+
                                  .015*d["games"] for d in report[split].values())
    save(a.output,report)


if __name__=="__main__":
    main()
