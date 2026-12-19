"""Fit a same-price partner router from matched games using recent public quotes."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from simulator import Action
from train_competing_project_rank import dice,prior,source,write_raw
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_midgame_economy_router import fit,assign,shuffle_controls
from train_opening_economy_router import portfolio
from train_premium_retry_protocol import resolution

SEED=42747000
ARMS=("anchor","static","signal")
FIELDS=("exact_deals","rejections","other_resolutions")
WINDOW=16


class Demand:
    """Outgoing quote authors reveal desired resources, not exact holdings."""
    def __init__(self):
        self.turn=0
        self.last={}

    def update(self,events):
        for e in events:
            if e.viewers is not None:
                continue
            if e.kind=="turn":
                self.turn+=1
            if e.kind in ("offer","counter"):
                q,=e.data
                for want,n in enumerate(q.take):
                    for pay,m in enumerate(q.give):
                        if n and m:
                            self.last[q.maker,want,pay]=self.turn

    def evidence(self,seat,want,pay):
        age=self.turn-self.last.get((seat,want,pay),-1000)
        return max(0,(WINDOW-age)/WINDOW)


def proposal(bot,v,a,demand):
    if (v.phase!="main" or v.offer is not None or a.kind!="offer"
        or max(v.scores)>=9 or v.scores[v.seat]>=8
        or any(x.kind in ("city","settlement") for x in v.actions)):
        return None
    anchor,give,take=a.args
    if anchor is None or sum(give)!=1 or sum(take)!=1:
        return None
    want,pay=give.index(1),take.index(1)
    p={j:bot.tracker.afford_probability(j,take) for j in range(4) if j!=v.seat}
    s={j:demand.evidence(j,want,pay) for j in p}
    allowed=[j for j in p if j!=anchor and p[j]>=max(.15,.60*p[anchor])
             and v.hand_sizes[j]>=1 and v.scores[j]<=v.scores[anchor]+1]
    if not allowed:
        return None
    static=max(allowed,key=lambda j:(p[j],-v.scores[j],-((j-v.seat)%4)))
    evidence=max(allowed,key=lambda j:(s[j],p[j],-((j-v.seat)%4)))
    if s[evidence]<=s[anchor] or s[evidence]<=0:
        return None
    return static,evidence,p,s


def play(r,k):
    s=source(*(r[j] for j in ("seed","order","seat","strict")))
    g=s.game
    p=r["seat"]
    g.dice=dice((r["seed"]*8+p*2+r["strict"])^0xC408)
    x=trigger=watch=None
    edited=0
    c=Counter()
    demand=Demand()
    offset=0
    trace=sha256()
    for i in range(20000):
        events=g.events[offset:]
        offset=len(g.events)
        demand.update(events)
        if events:
            trace.update(repr(events).encode())
        if watch is not None:
            begin,sent=watch
            signal=resolution(g.events[begin:],p,sent)
            if signal:
                c[{"trade":"exact_deals","reject":"rejections","abort":"other_resolutions"}[signal]]+=1
                watch=None
        if g.winner is not None:
            return dict(x=x,trigger=trigger,win=int(g.winner==p),edits=edited,turn=g.turn,
                        stats=[c[j] for j in FIELDS],trace=trace.hexdigest())
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==p and trigger is None and not guard and not locked(bot):
            q=proposal(bot,v,a,demand)
            if q:
                static,signal,prob,ev=q
                j,give,take=a.args
                trigger=[v.turn,i,j,static,signal,give,take]
                x=[*portfolio(v),v.turn/60,v.scores[p]/9,prob[j],prob[static],prob[signal],
                   ev[j],ev[static],ev[signal],(v.scores[signal]-v.scores[j])/3,
                   (v.hand_sizes[signal]-v.hand_sizes[j])/5,int(static!=signal)]
                pick=(j,static,signal)[k]
                a=Action("offer",(pick,give,take))
                g.validate(a)
                edited=int(pick!=j)
                watch=(len(g.events),a)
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
            picks=dict(anchor=0,static=1,signal=2,constant=model["constant"] if r["trigger"] is not None else 0,router=chosen)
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
    p.add_argument("--fit-boards",type=int,default=36)
    p.add_argument("--hold-boards",type=int,default=72)
    a=p.parse_args()
    if any(not 0<n<=600 or n%6 for n in (a.fit_boards,a.hold_boards)):
        p.error("Use disjoint whole order blocks")
    docs=Path("docs")
    catalog={k["id"]:k for k in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/catalog[k]["path"]).read_bytes() for k in (prior.CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=prior.PIN:
        raise ValueError("Wrong champion")
    report=dict(seed=a.seed,boards={"fit":a.fit_boards,"hold":a.hold_boards},arms=ARMS,hashes={},passed=False,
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
            print(split,{b:{k:d[k] for k in ("games","triggered",*ARMS,"router","router_edited_games")}
                         for b,d in report[split].items()},flush=True)
            if split=="hold":
                report["passed"]=all(d["router_edited_games"]>=12 and d["different"]>=12 and
                    d["router"]>=max(d[k] for k in ("anchor","constant","static","signal","shuffled_95pct"))+
                                  .015*d["games"] for d in report[split].values())
    save(a.output,report)


if __name__=="__main__":
    main()
