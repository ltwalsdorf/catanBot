"""Compare a fixed future against resampled hidden future randomness as a rollout teacher."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from subprocess import check_output

from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from planning_move_rank_stratified import NAMES, STRATA, menu, target_available
from planning_winning_offer import policy
from run import Simulation
import train_discard_horizon as core
from train_planning_v2 import save
import validate_strong as standard

TAPES=24
BAND=31447000


def init(root,champ,graph):
    core.policy=policy
    core.init(root,champ,graph)


def worlds(board, seat, turn):
    if not 0 <= turn < 1024:
        raise ValueError("Unexpected turn outside seed allocation")
    base=((board*4+seat)*1024+turn)*64
    return [(base+i,None) for i in range(8)] + [(base+i,base+32+i) for i in range(16)]


def sampled_future(game, seed):
    # Sample only unrealized developments and future theft randomness.
    # Hands, bank, scores, already drawn cards and prior observers stay fixed.
    game.deck=sorted(game.deck)
    Random(seed).shuffle(game.deck)
    game.rng=Random(seed ^ 0x5EEDBADC0FFEE)


def collect(job):
    board,seat,offset,strict=job
    order=offset%6
    group=(offset//6+seat)%3
    stratum=STRATA[group]
    trade=False
    wanted=(9,17,25,33)[(offset+seat)%4]
    sim=Simulation(board,core.seats_for(core._INCUMBENT,board,seat,standard.ORDERS[order],strict),
                   resource_observers=True)
    result=dict(seed=board,seat=seat,strict=strict,order=order,target="trade" if trade else "economic",
                stratum=stratum,fold="hold" if (offset//6)%4==3 else "fit",position=None)
    for _ in range(20000):
        if sim.game.winner is not None:
            return result
        bot,v=sim.decision()
        locked=bool(getattr(bot,"cert_queue",()))
        a=bot.choose(v)
        options=menu(bot,v,a,trade) if (v.seat==seat and v.turn>=wanted and not locked and target_available(v,stratum) and
                not getattr(bot,"last_certificate",()) and not getattr(bot,"last_winning_quote",())) else ()
        if not options:
            sim.advance(a)
            continue
        z=v.turn
        tapes=worlds(board,seat,z)
        memo={}
        for b in sim.bots:
            actual=getattr(b,"bot",b)
            if hasattr(actual,"model"):
                memo[id(actual.model)]=actual.model
        def branch(action,dice_seed,world_seed):
            s=deepcopy(sim,dict(memo))
            s.game.dice=dice(dice_seed)
            if world_seed is not None:
                sampled_future(s.game,world_seed)
            s.advance(action)
            near=None
            for _ in range(20000):
                g=s.game
                if near is None and (g.turn>=z+8 or g.winner is not None):
                    near=g.score(seat,True)-max(g.score(q,True) for q in range(4) if q!=seat)
                if g.winner is not None:
                    return int(g.winner==seat),g.score(seat,True),near,g.turn
                b,w=s.decision();s.advance(b.choose(w))
            raise RuntimeError("Unfinished action branch")
        # Index zero is always the incumbent. Rank only the alternatives by
        # the incumbent's prior; terminal outcomes are not used to form pools.
        options=(options[0], *sorted(options[1:], key=lambda row: (
            -bot.score(v,row[0]), row[0].kind, row[0].args)))
        rows=[]
        for act,x in options[:3]:
            if len(x)!=len(NAMES):
                raise AssertionError("Feature dimension mismatch")
            rows.append({"action":[act.kind,act.args],"features":[round(t,7) for t in x],
                         "tapes":[branch(act,*key) for key in tapes]})
        result["position"]=dict(turn=z,tapes=tapes,actions=rows)
        return result
    raise RuntimeError("Unfinished source game")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--boards",default=24,type=int)
    p.add_argument("--workers",default=7,type=int)
    p.add_argument("--seed",default=BAND,type=int)
    a=p.parse_args()
    if a.boards<24 or a.boards%24:
        p.error("use equally balanced 24-board blocks")
    docs=Path("docs")
    records={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champ=(docs/records[CONTROL]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:raise ValueError("Wrong champion")
    graph=(docs/records["graph-imitation"]["path"]).read_bytes()
    meta=dict(champion=CONTROL,champion_sha256=PIN,seed=a.seed,boards_per_regime=a.boards,
              features=NAMES,tapes=TAPES,strata=STRATA[:3],maximum_menu_size=3,worlds_layout={"fixed_proposal":[0,8],"varying_proposal":[8,16],"varying_audit":[16,24]},
              collector_sha256=sha256(Path("training/jobs/collect_future_world_teacher.py").read_bytes()).hexdigest(),menu_sha256=sha256(Path("training/policies/planning_move_rank_stratified.py").read_bytes()).hexdigest(),heldout="every fourth six-board block per regime",
              simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              graph_sha256=sha256(graph).hexdigest(),head=check_output(["git","rev-parse","HEAD"],text=True).strip())
    meta=json.loads(json.dumps(meta))
    checkpoint=a.output.with_suffix(".partial.json")
    if checkpoint.exists():
        old=json.loads(checkpoint.read_text())
        if old["meta"]!=meta:raise ValueError("Incompatible checkpoint")
        rows={(r["seed"],r["seat"]):r for r in old["rows"]}
    else:
        rows={}
    jobs=[(a.seed+1000*strict+i,s,i,strict) for strict in (False,True) for i in range(a.boards) for s in range(4)]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        queue=(j for j in jobs if j[:2] not in rows)
        for i,r in enumerate(pool.map(collect,queue,chunksize=1),1):
            rows[r["seed"],r["seat"]]=r
            if i%12==0:
                save(checkpoint,dict(meta=meta,rows=[rows[k] for k in sorted(rows)]))
                print(len(rows),"of",len(jobs),"source contexts",flush=True)
    ordered=[rows[k] for k in sorted(rows)]
    z=a.output.with_suffix(".labels.json.gz")
    with z.open("wb") as raw,gzip.GzipFile(fileobj=raw,mode="wb",filename="",mtime=0) as g:
        g.write(json.dumps(ordered,separators=(",",":"),sort_keys=True).encode())
    summary=dict(meta=meta,source_games=len(rows),contexts=sum(bool(r["position"]) for r in ordered),
                 continuations=sum(len(p["actions"])*TAPES for r in ordered if (p:=r["position"])),
                 raw_sha256=sha256(z.read_bytes()).hexdigest())
    def key(r):
        return "/".join((r["fold"], "strict" if r["strict"] else "ordinary", r["stratum"], str(r["seat"]), str(r["order"])))
    summary["scheduled"]=dict(sorted(Counter(key(r) for r in ordered).items()))
    summary["realized"]=dict(sorted(Counter(key(r) for r in ordered if r["position"]).items()))
    summary["action_support"]=dict(Counter(x["action"][0] for r in ordered if (p:=r["position"]) for x in p["actions"]))
    save(a.output,summary)
    checkpoint.unlink(missing_ok=True)
    print(summary["contexts"],"contexts",summary["continuations"],"complete rollouts",flush=True)


if __name__=="__main__":
    main()
