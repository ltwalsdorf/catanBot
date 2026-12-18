"""Count fit-prefix eligibility bottlenecks without sampling counterfactual outcomes."""
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
from pathlib import Path

import train_monopoly_equal_intake_rank as t


def job(args):
    sim=t.c.source(*args)
    n=Counter()
    for i in range(20000):
        if sim.game.winner is not None:
            return n
        bot,v=sim.decision()
        before=t.c.locked(bot)
        a=bot.choose(v)
        p=v.seat
        if p==args[2] and a.kind=="monopoly":
            n["chosen"]+=1
            if before or t.c.locked(bot) or v.phase!="main" or v.offer is not None:
                sim.advance(a)
                continue
            n["unlocked"]+=1
            if v.turn<12 or not 3<=v.scores[p]<=8 or max(v.scores)>=9 or bot.score(v,a)>=100:
                sim.advance(a)
                continue
            n["score_window"]+=1
            leader=max([(p+d)%4 for d in (1,2,3)],key=v.scores.__getitem__)
            goals=tuple(k for k,_ in t.options(v,leader) if k in t.KINDS)
            beliefs=bot.beliefs(leader)
            if v.scores[leader]>=5 and goals and beliefs:
                n["leader_beliefs"]+=1
                own=tuple(k for k,_ in t.options(v,p))
                r=a.args[0]
                size=t.take_count(v,r)
                after=lambda s,count:tuple(q+(count if j==s else 0) for j,q in enumerate(v.hand))
                equal=[b for b in v.actions if b.kind=="monopoly" and b!=a and
                       size>0 and t.take_count(v,b.args[0])==size]
                matched=[b for b in equal if t.project_set(after(b.args[0],size),own)==
                         t.project_set(after(r,size),own)]
                n["equal_intake"]+=bool(equal)
                n["matching_projects"]+=bool(matched)
                n["selected"]+=bool(t.menu(bot,v,a,i))
        sim.advance(a)
    raise ValueError("Unfinished source")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    docs=Path("docs")
    cat={x["id"]:x for x in json.loads((docs/"bots.json").read_bytes())}
    champ=json.loads((docs/cat[t.c.CONTROL]["path"]).read_bytes())
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    args=t.schedule(t.BAND)["fit"][:384]
    counts={"ordinary":Counter(),"strict":Counter()}
    with ProcessPoolExecutor(7,initializer=t.c.init,initargs=(str(docs/"runtime"),champ,graph)) as pool:
        for j,r in zip(args,pool.map(job,args,chunksize=2),strict=True):
            counts["strict" if j[3] else "ordinary"].update(r)
    t.c.save(a.output,dict(sources=len(args),board_seed_start=t.BAND,counts=counts))
    print(counts)


if __name__=="__main__":
    main()
