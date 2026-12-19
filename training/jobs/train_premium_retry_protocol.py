"""Compare premium-first quotes with and without a single rejected-quote retry."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output


from simulator import Action,covers
from train_competing_project_rank import dice,prior,source,write_raw
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_midgame_economy_router import fit,assign,shuffle_controls
from train_opening_economy_router import portfolio

SEED=42647000
ARMS=("anchor","premium_only","retry")
FIELDS=("offers","premium_closed","retry_offers","retry_closed","net_cards","direct_closed")


def proposal(bot,v,a):
    if (v.phase!="main" or v.offer is not None or a.kind!="offer"
            or max(v.scores)>=9 or v.scores[v.seat]>=8):
        return None
    partner,give,take=a.args
    if partner is None or sum(give)!=1 or sum(take)!=1 or v.hand_sizes[partner]<3:
        return None
    k=take.index(1)
    more=take[:k]+(2,)+take[k+1:]
    base=bot.tracker.afford_probability(partner,take)
    high=bot.tracker.afford_probability(partner,more)
    if high<.08 or high<.25*base:
        return None
    return Action("offer",(partner,give,more)),base,high


def resolution(events,p,sent):
    partner,give,take=sent.args
    for e in events:
        if e.kind=="trade":
            q,=e.data
            if (q.maker,q.target,q.give,q.take)==(p,partner,give,take):
                return "trade"
            return "abort"
        if e.kind=="reject":
            return "reject" if e.data==(partner,) else "abort"
        if e.kind in ("cancel","counter","turn"):
            return "abort"
    return None


def retry_ok(v,a,original):
    return (v.phase=="main" and a.kind=="end" and v.offer is None
            and max(v.scores)<9 and Action("offer") in v.actions
            and not any(m.kind in ("city","settlement") for m in v.actions)
            and covers(v.hand,original.args[1]))


def play(r,k):
    s=source(*(r[j] for j in ("seed","order","seat","strict")))
    g=s.game
    p=r["seat"]
    g.dice=dice((r["seed"]*8+p*2+r["strict"])^0xA29D)
    x=trigger=watch=None
    retry=None
    edited=0
    tried_turn=None
    c=Counter()
    for i in range(20000):
        if watch is not None:
            begin,sent,original,stage,turn=watch
            signal=resolution(g.events[begin:],p,sent)
            if signal is not None:
                if signal=="trade":
                    c["direct_closed"]+=1
                    c["net_cards"]+=sum(sent.args[2])-sum(sent.args[1])
                    if stage in ("premium","retry"):
                        c[stage+"_closed"]+=1
                if signal=="reject" and k==2 and stage=="premium":
                    retry=(original,turn)
                watch=None
        if g.winner is not None:
            return dict(x=x,trigger=trigger,win=int(g.winner==p),edits=edited,turn=g.turn,
                        stats=[c[j] for j in FIELDS])
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==p and retry and v.offer is None:
            original,turn=retry
            retry=None
            if not guard and not locked(bot) and v.turn==turn and retry_ok(v,a,original):
                g.validate(original)
                a=original
                edited+=1
                c["retry_offers"]+=1
                watch=(len(g.events),a,original,"retry",turn)
        elif (v.seat==p and not guard and not locked(bot) and watch is None and tried_turn!=v.turn):
            q=proposal(bot,v,a)
            if q:
                b,base,high=q
                j=a.args[0]
                if trigger is None:
                    trigger=[v.turn,i,j,a.args[1],a.args[2]]
                    x=[*portfolio(v),v.turn/50,v.scores[p]/9,v.scores[j]/9,
                       v.hand_sizes[j]/10,base,high,*a.args[1],*a.args[2]]
                tried_turn=v.turn
                c["offers"]+=1
                stage="premium" if k else "native"
                watch=(len(g.events),b if k else a,a,stage,v.turn)
                if k:
                    g.validate(b)
                    a=b
                    edited+=1
        s.advance(a)
    raise ValueError("Unfinished complete game")


def match(keys):
    r=dict(zip(("seed","order","seat","strict"),keys,strict=True))
    arms=[play(r,k) for k in range(len(ARMS))]
    if any((q["x"],q["trigger"])!=(arms[0]["x"],arms[0]["trigger"]) for q in arms):
        raise ValueError("Action altered before its shared prefix")
    return {**r,"x":arms[0]["x"],"trigger":arms[0]["trigger"],
            "outcomes":[[q["win"],q["edits"],q["turn"]] for q in arms],
            "stats":[q["stats"] for q in arms]}


def metrics(rows,model):
    out={}
    fitted=assign(rows,model)
    shuffled=list(shuffle_controls(rows,fitted))
    for strict in (False,True):
        c=Counter()
        for r,chosen in zip(rows,fitted,strict=True):
            if r["strict"]!=strict:
                continue
            picks=dict(anchor=0,premium_only=1,retry=2,constant=model["constant"] if r["trigger"] is not None else 0,router=chosen)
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
                    d["router"]>=max(d[k] for k in ("anchor","constant","premium_only","retry","shuffled_95pct"))+
                                  .015*d["games"] for d in report[split].values())
    save(a.output,report)


if __name__=="__main__":
    main()
