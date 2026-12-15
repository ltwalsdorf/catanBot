"""Pair legal same-victim robber tiles to measure co-leaders' next paid build."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean,stdev
from math import sqrt
from subprocess import check_output

from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from planning_counteroffer import possible_builds
from planning_robber_covariance import inputs,DICE
from planning_winning_offer import policy
from run import Simulation
from simulator import COSTS,covers
from survey_midgame_branches import snapshot
import train_discard_horizon as core
from train_planning_v2 import save
import validate_strong as standard

PANELS={"fit_mixed":(23547000,30,False),"fit_strict":(23548000,30,True),
        "held_mixed":(23551000,48,False),"held_strict":(23552000,48,True)}
POINTS=frozenset(("city","settlement"))
MASKS=(0xC49218,0x83B4AA,0xF2419E)
MODES=("clockwise","pooled")

def init(root,c,graph):
    core.policy=policy
    core.init(root,c,graph)

def leaders(v):
    foes=[(v.seat+j)%4 for j in (1,2,3)]
    top=max(v.scores[p] for p in foes)
    return tuple(p for p in foes if v.scores[p]==top)

@lru_cache(maxsize=24576)
def fund(gap,rolls,cost_a,cost_b,dist):
    # The state is current holdings, capped at the largest target recipe.
    if (cost_a is not None and covers(gap,cost_a)) or (cost_b is not None and covers(gap,cost_b)):
        return 1.
    if not rolls:return 0.
    bounds=tuple(max(x,y) for x,y in zip(cost_a or (0,)*5,cost_b or (0,)*5))
    return sum(w*fund(tuple(min(c,g+h) for c,g,h in zip(bounds,gap,inc)),
                      rolls-1,cost_a,cost_b,dist) for inc,w in dist)/36

def risk(v,bot,a,p):
    goals=possible_builds(v,p)
    city=COSTS["city"] if "city" in goals else None
    settlement=COSTS["settlement"] if "settlement" in goals else None
    if not goals:return 0.
    bounds=tuple(max(x,y) for x,y in zip(city or (0,)*5,settlement or (0,)*5))
    bins=Counter()
    for row,w in zip(inputs(v.board,v.buildings,v.bank,a.args[0]),DICE):bins[row[p]]+=w
    dist=tuple(sorted(bins.items()))
    book=bot.beliefs(p)
    total=sum(book.values())
    if not total:return 0.
    horizon=(p-v.seat)%4
    # Use only seat distance for the public forecast. This deliberately omits
    # a possible additional current-turn roll after a pre-roll Knight.
    num=0.
    for h,w in sorted(book.items(),key=lambda x:(-x[1],x[0]))[:8]:
        def get(q):
            return fund(tuple(min(n,c) for n,c in zip(q,bounds)),horizon,city,settlement,dist)
        if p==a.args[1] and sum(h):
            num+=w*sum(q*get(h[:r]+(q-1,)+h[r+1:]) for r,q in enumerate(h) if q)/sum(h)
        else:
            num+=w*get(h)
    return num/total

def forecast(v,bot,a,lead):
    values=tuple(risk(v,bot,a,p) for p in lead)
    product=1.
    for x in values:product*=1-x
    # Pooling estimates which of several co-leaders might score; independence
    # between their funding events is an explicit approximation, not a claim.
    return {"clockwise":values[0],"pooled":1-product,"each":values}

def tile_pair(v,bot,a,lead,rng):
    if v.scores[lead[0]]<5 or len(lead)<2 or a.args[1] is None:return ()
    base=bot.score(v,a)
    options=[b for b in v.actions if b.kind=="robber" and b.args[0]!=a.args[0]
             and b.args[1]==a.args[1] and bot.score(v,b)>=base-2.4]
    if not options:return ()
    # Uniform among credible tiles without seeing either predictor or outcome.
    b=rng.choice(sorted(options,key=lambda a:a.args[0]))
    return b,forecast(v,bot,a,lead),forecast(v,bot,b,lead)

def branch(src,a,focal,lead,tape):
    sim=snapshot(src)
    g=sim.game
    first=g.turn
    order={p:first+(p-focal)%4 for p in range(4) if p!=focal}
    # Also observe focal safety on the following own turn, not the current
    # partially completed turn; stop after everyone has one full chance.
    order[focal]=first+4
    ready={p:None for p in order}
    paid={p:0 for p in order}
    g.dice=dice(tape)
    g.validate(a)
    sim.advance(a)
    for _ in range(1500):
        if g.winner is not None or g.turn>first+4:break
        b,v=sim.decision()
        p=g.active
        own=g.turn==order[p] and v.seat==p and v.phase=="main" and v.offer is None
        if own and ready[p] is None:ready[p]=int(any(k.kind in POINTS for k in v.actions))
        act=b.choose(v)
        if own and act.kind in POINTS:paid[p]+=1
        sim.advance(act)
    else:raise RuntimeError("Paired branch action bound")
    return {"ready":[ready[p] for p in range(4)],
        "paid":[paid[p] if ready[p] is not None or g.turn>order[p] else None for p in range(4)],
        "early_winner":g.winner,"end_turn":g.turn,
        "rolls":[e.data[1] for e in g.events[len(src.game.events):] if e.kind=="roll"]}

def game(job):
    name,i,seed,p,strict=job
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    g=sim.game;rng=Random(seed*4+p+0xABBE20)
    opportunities=0
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision()
        queued=v.seat==p and bool(b.cert_queue)
        a=b.choose(v)
        if v.seat==p and v.phase=="robber" and a.kind=="robber" and not (
              queued or b.last_certificate or b.last_winning_quote):
            opportunities+=1
            lead=leaders(v)
            result=tile_pair(v,b,a,lead,rng)
            if result:
                alt,old,new=result
                data=[]
                for mask in MASKS:
                    tape=(seed*4+p)^mask
                    left,right=(branch(sim,x,p,lead,tape) for x in (a,alt))
                    length=min(len(left["rolls"]),len(right["rolls"]))
                    assert left["rolls"][:length]==right["rolls"][:length]
                    data.append([left,right])
                return dict(seed=seed,seat=p,order=i%6,turn=v.turn,opportunities=opportunities,
                    scores=v.scores,leaders=lead,clockwise=lead[0],victim=a.args[1],
                    tiles=[a.args[0],alt.args[0]],prior_margin=b.score(v,alt)-b.score(v,a),
                    forecast=[old,new],tapes=data)
        sim.advance(a)
    else:raise RuntimeError("Unfinished source")
    return dict(seed=seed,seat=p,order=i%6,opportunities=opportunities)

def outcome(branch,lead,k):
    values=[branch[k][p] for p in lead]
    # Complete-case pair across all co-leaders; early winner remains in data.
    return None if None in values else int(any(values))

def subsample(rows,k):
    data=[]
    for r in rows:
        if "tapes" not in r:continue
        labels=[]
        for old,new in r["tapes"]:
            y0,y1=(outcome(b,r["leaders"],k) for b in (old,new))
            if y0 is not None and y1 is not None:labels.append(y1-y0)
        if labels:
            data.append((r["seed"],mean(labels),{m:r["forecast"][1][m]-r["forecast"][0][m] for m in MODES}))
    return data

def fit(rows,m):
    # Nonnegative ridge slope, zero intercept because exchanging the two
    # options negates the treatment effect. Scale cap predeclared.
    return min(4.,max(0.,sum(y*x[m] for _,y,x in rows)/(.04+sum(x[m]**2 for _,_,x in rows))))

def compare(rows,slopes):
    if not rows:return {}
    by=Counter(seed for seed,_,_ in rows)
    report={}
    for m,s in (*slopes.items(),("zero",0.)):
        errors=[(s*x.get(m,0.)-y)**2 for _,y,x in rows]
        report[m]=sum(e/by[r[0]] for e,r in zip(errors,rows))/len(by)
    pairs={}
    for seed,y,x in rows:
        z=(slopes["clockwise"]*x["clockwise"]-y)**2-(slopes["pooled"]*x["pooled"]-y)**2
        pairs[seed]=pairs.get(seed,0.)+z/by[seed]
    d=mean(pairs.values());se=stdev(pairs.values())/sqrt(len(pairs)) if len(pairs)>1 else 0.
    return {"cases":len(rows),"boards":len(by),"changes":sum(y!=0 for _,y,_ in rows),
            "mse":report,"mse_gain_c95":[d-1.96*se,d+1.96*se]}

def main():
    p=ArgumentParser(description=__doc__)
    for name in ("pages","output"):p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    model=a.pages/"models"/(CONTROL+".json")
    assert sha256(model.read_bytes()).hexdigest()==PIN
    config=json.loads(model.read_text())
    cat={r["id"]:r for r in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    meta=dict(experiment=216,diagnostic_only=True,incumbent=CONTROL,incumbent_sha256=PIN,
        graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",opponents=[CONTROL,"graph-imitation","planning"],panels=PANELS,tape_masks=MASKS)
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else {**meta,"positions":{}}
    assert all(r.get(k)==v for k,v in meta.items())
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),config,graph)) as pool:
        for name,(start,n,strict) in PANELS.items():
            rows=r["positions"].setdefault(name,[])
            jobs=((name,i,start+i,f,strict) for i in range(n) for f in range(4))
            done={(y["seed"],y["seat"]) for y in rows}
            jobs=[x for x in jobs if (x[2],x[3]) not in done]
            for i,result in enumerate(pool.map(game,jobs,chunksize=2)):
                rows.append(result)
                if i%24==23:save(a.output,r)
            save(a.output,r);print(name,sum("tapes" in x for x in rows),"/",len(rows),flush=True)
    r["evaluation"]={}
    for k in ("ready","paid"):
        records={name:subsample(rows,k) for name,rows in r["positions"].items()}
        fit_rows=records["fit_mixed"]+records["fit_strict"]
        slopes={m:fit(fit_rows,m) for m in MODES}
        r["evaluation"][k]={"slopes":slopes,**{name:compare(rows,slopes) for name,rows in records.items()}}
    r["coverage"]={name:{"positions":sum("tapes" in x for x in rows),
         "tapes":sum(len(x.get("tapes",[])) for x in rows),
         "early_endings":sum(b["early_winner"] is not None for x in rows for fork in x.get("tapes",[]) for b in fork)}
         for name,rows in r["positions"].items()}
    ready=r["evaluation"]["ready"]
    evidence=all((d:=ready.get(n)) and d["changes"]>=12 and d["mse"]["pooled"]<d["mse"]["zero"]
                 and d["mse_gain_c95"][0]>0 for n in ("held_mixed","held_strict"))
    r["decision"]="diagnostic supports testing a policy on new seeds" if evidence else "insufficient held evidence for co-leader scoring policy"
    save(a.output,r)
    print(json.dumps(r["evaluation"]),r["decision"],flush=True)

if __name__=="__main__":main()
