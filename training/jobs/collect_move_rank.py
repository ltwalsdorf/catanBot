"""Collect cross-family legal move rankings from replicated full-game returns."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from planning_action_value import FEATURES, context, features
from planning_trade_defense import payer_bundles
from planning_winning_offer import policy
from run import Simulation
from simulator import Action
import train_discard_horizon as core
from train_planning_v2 import save
import validate_strong as standard

ECON=("city","settlement","buy","road","bank","end")
NAMES=FEATURES+("trade_accept","trade_wait",*("trade_out_"+str(i) for i in range(5)),
                *("trade_in_"+str(i) for i in range(5)),"my_points","rival_points","my_hand")
TAPES=8
BAND=30147000


def init(root,champ,graph):
    core.policy=policy
    core.init(root,champ,graph)


def menu(bot,v,anchor,trade):
    if v.phase!="main" or max(v.scores)>=9 or v.scores[v.seat]<3:
        return ()
    public=(v.scores[v.seat]/10,max(s for i,s in enumerate(v.scores) if i!=v.seat)/10,sum(v.hand)/12)
    if trade:
        if v.offer is None or anchor.kind not in ("accept","reject") or not all(
                Action(k) in v.actions for k in ("accept","reject")):
            return ()
        _,out,inc=payer_bundles(v.offer,v.seat)
        def inputs(a):
            use=a.kind=="accept"
            return (0.,)*len(FEATURES)+(float(use),float(not use),*(n/3*use for n in (*out,*inc)),*public)
        return tuple((a,inputs(a)) for a in (anchor,Action("reject" if anchor.kind=="accept" else "accept")))
    if v.offer is not None or anchor.kind not in ECON:
        return ()
    anchor_score=bot.score(v,anchor)
    best={}
    for a in v.actions:
        if a.kind not in ECON or a.kind==anchor.kind:
            continue
        s=bot.score(v,a)
        if s>=100:
            return ()
        if s>=anchor_score-5.5 and (a.kind not in best or s>best[a.kind][0]):
            best[a.kind]=(s,a)
    if anchor_score>=100 or len(best)<2:
        return ()
    others=sorted(best.values(),key=lambda q:(-q[0],q[1].kind))[:3]
    ctx=context(v)
    return tuple((a,(*features(bot,v,a,s,ctx),*((0.,)*12),*public))
                 for s,a in ((anchor_score,anchor),*others))


def collect(job):
    board,seat,offset,strict=job
    order=offset%6
    trade=(offset//6+seat)%4==0
    wanted=(18,30,42,54)[(offset+seat)%4]
    sim=Simulation(board,core.seats_for(core._INCUMBENT,board,seat,standard.ORDERS[order],strict),
                   resource_observers=True)
    result=dict(seed=board,seat=seat,strict=strict,order=order,target="trade" if trade else "economic",
                fold="hold" if (offset//6)%4==3 else "fit",position=None)
    for _ in range(20000):
        if sim.game.winner is not None:
            return result
        bot,v=sim.decision()
        locked=bool(getattr(bot,"cert_queue",()))
        a=bot.choose(v)
        options=menu(bot,v,a,trade) if (v.seat==seat and v.turn>=wanted and not locked and
                not getattr(bot,"last_certificate",()) and not getattr(bot,"last_winning_quote",())) else ()
        if not options:
            sim.advance(a)
            continue
        z=v.turn
        base=((board*4+seat)*1024+z)*16
        tapes=[base+i for i in range(TAPES)]
        memo={}
        for b in sim.bots:
            actual=getattr(b,"bot",b)
            if hasattr(actual,"model"):
                memo[id(actual.model)]=actual.model
        def branch(action,key):
            s=deepcopy(sim,dict(memo))
            s.game.dice=dice(key)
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
        rows=[]
        for act,x in options:
            if len(x)!=len(NAMES):
                raise AssertionError("Feature dimension mismatch")
            rows.append({"action":[act.kind,act.args],"features":[round(t,7) for t in x],
                         "tapes":[branch(act,key) for key in tapes]})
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
              features=NAMES,tapes=TAPES,heldout="every fourth six-board block per regime",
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
    save(a.output,summary)
    checkpoint.unlink(missing_ok=True)
    print(summary["contexts"],"contexts",summary["continuations"],"complete rollouts",flush=True)


if __name__=="__main__":
    main()
