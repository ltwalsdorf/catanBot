"""Learn when a settlement fallback helps; audit actual next-lap survival."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from board import TOUCHES
from simulator import Action
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_recent_pooled_economic_rank import memory,dice,sampled_future
import train_frontier_reserve_rank as prior
import train_cross_architecture_proposals as ref
import train_graph_proposal_strata as framework



SEED=46047000
BOARDS=132
BUCKETS=("reserves",)
QUOTA={"fit":10,"hold":8}
TAPES={"fit":8,"hold":12}
core=ref.core


def census(keys):
    s=core.source(*keys)
    found={}
    for i in range(20000):
        if s.game.winner is not None or found:
            return {**dict(zip(ref.KEYS,keys,strict=True)),"menus":found}
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and not guard and not locked(bot):
            p=prior.capture(bot,v,a,i).get("reserves")
            if p:
                found["reserves"]=p
        s.advance(a)
    raise ValueError("Unfinished source")


def sites(game,seat):
    return set(core.access(tuple(game.buildings),tuple(game.roads),seat))


def surviving(g,seat,targets,pips):
    accessible=sites(g,seat)
    return max((pips[x] for x in targets
                if x in accessible or (g.buildings[x] and g.buildings[x][0]==seat)),default=0)


def branch(sim,a,key,seat):
    s=deepcopy(sim,memory(sim))
    g=s.game
    g.dice=dice(key^0x326D59)
    sampled_future(g,key^0x326D3A)
    start=g.turn
    # Fix the pip weights at intervention time, before any future robber moves.
    pips=[sum(6-abs(7-g.board.numbers[t]) for t in adj if g.board.numbers[t] and t!=g.robber)
          for adj in TOUCHES]
    g.validate(a)
    s.advance(a)
    targets=sites(g,seat)
    if a.kind=="settlement":
        targets.add(a.args[0])
    reserve=None
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),g.turn,reserve]
        if reserve is None and g.turn>start and g.active==seat and g.phase=="roll":
            reserve=surviving(g,seat,targets,pips)
        bot,v=s.decision()
        s.advance(bot.choose(v))
    raise ValueError("Unfinished rollout")


def mechanism(data):
    result={}
    for strict in (False,True):
        count=Counter()
        for r in data:
            if r["strict"]!=strict:
                continue
            for tape in r["position"]["rollouts"]:
                if any(z[2] is None for z in tape):
                    count["censored_triplets"]+=1
                    continue
                count["complete_triplets"]+=1
                for k,x in zip(("anchor","score","reserve"),tape,strict=True):
                    count[k+"_total_pips"]+=x[2]
                    count[k+"_had_site"]+=int(x[2]>0)
        result[str(int(strict))]=dict(count)
    return result


def label(job):
    r,n=job
    s=core.source(*(r[k] for k in ref.KEYS))
    p=r["position"]
    for i in range(p["step"]+1):
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if i!=p["step"]:
            s.advance(a)
    if v.seat!=r["seat"] or guard or locked(bot) or prior.capture(bot,v,a,i).get(r["bucket"])!=p:
        raise ValueError("Failed exact settlement-frontier replay")
    options=[Action(k,tuple(args)) for k,args in p["actions"]]
    key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(key*16,key*16+n))
    outcomes=[[branch(s,m,t,r["seat"]) for m in options] for t in tapes]
    return {**r,"position":{**p,"tapes":tapes,"rollouts":outcomes}}


def setup():
    init,pins=framework.setup()
    pins["framework"]=pins.pop("job")
    pins["job"]=sha256(Path(__file__).read_bytes()).hexdigest()
    pins["prior"]=sha256(Path(prior.__file__).read_bytes()).hexdigest()
    return init,pins


def configure():
    framework.SEED=SEED
    framework.BOARDS=BOARDS
    framework.BUCKETS=BUCKETS
    framework.QUOTA=QUOTA


def renamed(m):
    def cell(c):
        # Shared control metrics use historic Graph names; this arm has no Graph adviser.
        return {k.replace("graph","frontier"):v for k,v in c.items()}
    return {k:dict(total=cell(x["total"]),cells={b:cell(c) for b,c in x["cells"].items()})
            for k,x in m.items()}


def main():
    configure()
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    path=a.output
    path.parent.mkdir(parents=True,exist_ok=True)
    init,pins=setup()
    out=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
             boards=BOARDS,seed=SEED,quota=QUOTA,tapes=TAPES,files={},coverage={},pins=pins,gate=False)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(census,framework.jobs(fold),chunksize=2))
            out["files"][fold+"_census"]=core.write_raw(path.with_suffix(f".{fold}-census.json.gz"),rows)
            out["coverage"][fold]=framework.coverage(rows)
            selection=framework.select(rows,fold)
            print(fold,out["coverage"][fold],"selected",len(selection),flush=True)
            if not selection:
                out["decision"]=f"{fold}: insufficient independent opportunities"
                break
            data=list(pool.map(label,((r,TAPES[fold]) for r in selection),chunksize=1))
            out["files"][fold+"_labels"]=core.write_raw(path.with_suffix(f".{fold}-labels.json.gz"),data)
            if fold=="fit":
                model=ref.fit_heads(data)
                p=path.with_suffix(".model.json")
                save(p,model)
                out["files"]["model"]=sha256(p.read_bytes()).hexdigest()
            m=framework.metrics(data,model)
            out[fold]=renamed(m)
            out[fold]["mechanism"]=mechanism(data)
            print(fold,out[fold],flush=True)
            if fold=="hold":
                out["gate"]=framework.gate(m)
                out["decision"]="Queue 1,008-game prospective comparison" if out["gate"] else "No advancement from paired diagnostic"
    save(path,out)


if __name__=="__main__":
    main()
