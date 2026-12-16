"""Fit a TD blend and Monte Carlo on identical fresh, paired action branches."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import numpy as np

from fit_dense_value import CONTROL,PIN
from planning_certified_finish import initial
from planning_dense_residual import eligible
from planning_dense_value import sigmoid,state_vector
from planning_lap_backup import ARCH,options,policy
from run import Simulation
from survey_midgame_branches import snapshot
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard

SOURCES=((17927000,48,"mixed","fit"),(17928000,48,"strict","fit"),
         (17929000,36,"mixed","held"),(17930000,36,"strict","held"))
MASKS=(0x613E91A5,0x2039CD6B)
BOOT=None
FLOOR=.035
REG=.14

def init(root,c,graph,boot):
    global BOOT
    BOOT=boot
    core.init(root,c,graph)

def roll(start,a,tape,p):
    sim=snapshot(start)
    g=sim.game
    start_turn=g.turn
    rnd=Random(tape)
    g.dice=iter(tuple(rnd.randint(1,6)+rnd.randint(1,6) for _ in range(2000)))
    sim.advance(a)
    lap=None
    for _ in range(20000):
        if g.winner is not None:
            y=int(g.winner==p)
            return [y,y if lap is None else lap, g.turn, lap is None]
        bot,v=sim.decision()
        if lap is None and g.turn==start_turn+4 and v.seat==p and v.phase=="main" and v.offer is None:
            sx=state_vector(v,initial(v))
            lap=sigmoid(sum(x*w for x,w in zip(sx,BOOT)))
        sim.advance(bot.choose(v))
    raise RuntimeError("Unfinished lap action branch")

def job(z):
    s,i,p,mode,fold=z
    c=core._INCUMBENT
    sim=Simulation(s,core.seats_for(c,s,p,standard.ORDERS[i%6],mode=="strict"),resource_observers=True)
    game=sim.game;rng=Random(s*4+p+0x2A8459)
    count=0;case=None;seen=set()
    for _ in range(20000):
        if game.winner is not None:break
        b,v=sim.decision()
        lock=bool(getattr(b,"cert_queue",()) and b.cert_turn==v.turn and b.cert_queue[0] in v.actions)
        a=b.choose(v)
        if v.seat==p and v.turn not in seen and eligible(b,v,a,lock):
            pairs=options(b,v,a)
            if pairs:
                seen.add(v.turn)
                count+=1
                if rng.randrange(count)==0:
                    alt,x=rng.choice(pairs)
                    game.validate(alt)
                    case=(snapshot(sim),a,alt,x,v.turn)
        sim.advance(a)
    assert game.winner is not None
    r=dict(seed=s,seat=p,order=i%6,mode=mode,fold=fold,opportunities=count)
    if case:
        start,a,b,x,t=case
        r.update(turn=t,anchor=[a.kind,a.args],alternative=[b.kind,b.args],features=x,
                 results=[[k,roll(start,a,k,p),roll(start,b,k,p)] for k in [(s*4+p)^m for m in MASKS]])
    return r

def fit(rows,target):
    x=np.asarray([r["features"] for r in rows])
    def label(r):
        pair=[(b[0]-a[0],b[1]-a[1]) for _,a,b in r["results"]]
        mc=np.mean([d[0] for d in pair])
        if target=="monte_carlo":return mc
        return .60*mc+.40*np.mean([d[1] for d in pair])
    y=np.asarray([label(r) for r in rows])
    w=np.asarray([.8 if r["mode"]=="strict" else 1. for r in rows])
    scale=np.maximum(.20,np.sqrt(np.average(x*x,axis=0,weights=w)))
    z=x/scale
    penalty=np.eye(z.shape[1])*w.sum()*REG
    penalty[0,0]=0.01
    return np.linalg.solve(z.T@(z*w[:,None])+penalty,z.T@(w*y))/scale

def metrics(rows,w):
    x=np.array([r["features"] for r in rows]);pred=x@w+.018*np.minimum(0,x[:,1])
    kept=[r for r,q in zip(rows,pred) if q>FLOOR]
    y=np.array([np.mean([b[0]-a[0] for _,a,b in r["results"]]) for r in rows])
    return dict(cases=len(rows),selected=len(kept),cells=len({(r["seat"],r["order"]) for r in kept}),
        mse_terminal=float(np.mean((pred-y)**2)),
        nets=[sum(r["results"][i][2][0]-r["results"][i][1][0] for r in kept) for i in (0,1)])

def main():
    p=ArgumentParser(description=__doc__)
    for a in ("pages","output","data"):p.add_argument("--"+a,type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes();assert sha256(raw).hexdigest()==PIN
    c=json.loads(raw)
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    prev=Path("experiments/challengers/153/challenger-153-dense-value.json").read_bytes()
    boot=json.loads(prev)["fit_configs"]["dense-strong"]["dense_value"]["weights"]
    jobs=[(s+i,i,p,m,f) for s,n,m,f in SOURCES for i in range(n) for p in range(4)]
    rows=json.loads(a.data.read_text()) if a.data.exists() else {}
    todo=[z for z in jobs if f"{z[0]}:{z[2]}" not in rows]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),c,graph,boot)) as pool:
        for i,r in enumerate(pool.map(job,todo,chunksize=2),1):
            rows[f'{r["seed"]}:{r["seat"]}']=r
            if i%96==0:
                save(a.data,rows)
                print("Source games",len(rows),"/",len(jobs),flush=True)
    save(a.data,rows)
    assert len(rows)==len(jobs)
    exposures={}
    for _,n,m,f in SOURCES:
        rs=[r for r in rows.values() if (r["fold"],r["mode"])==(f,m)]
        cnt=Counter((r["seat"],r["order"]) for r in rs)
        assert len(cnt)==24 and set(cnt.values())=={n//6}
        cases=[r for r in rs if "results" in r]
        exposures[f+":"+m]=dict(assigned=len(rs),case_count=len(cases),cells=len({(r["seat"],r["order"]) for r in cases}),
            moves=dict(Counter(r["anchor"][0]+":"+r["alternative"][0] for r in cases)))
    train=[r for r in rows.values() if r["fold"]=="fit" and "results" in r]
    held=[r for r in rows.values() if r["fold"]=="held" and "results" in r]
    assert len(train)>=80 and len(held)>=60
    heads={}
    for name in ("monte_carlo","backup"):
        w=fit(train,name)
        cfg={**c,"architecture":ARCH,"lap_backup":dict(weights=w.round(9).tolist(),floor=FLOOR)}
        policy(1,0,cfg)
        stats={mode:metrics([r for r in held if r["mode"]==mode],w) for mode in ("mixed","strict")}
        heads[name]=dict(config=cfg,held=stats)
    mixed=heads["backup"]["held"]["mixed"];strict=heads["backup"]["held"]["strict"]
    enough=(all(s["selected"]>=16 and s["cells"]>=8 and min(s["nets"])>=0 for s in (mixed,strict)) and
            sum(mixed["nets"])>=max(1,sum(heads["monte_carlo"]["held"]["mixed"]["nets"])+1) and
            sum(strict["nets"])>=sum(heads["monte_carlo"]["held"]["strict"]["nets"]))
    save(a.output,dict(experiment=159,incumbent=CONTROL,incumbent_config=c,incumbent_config_sha256=PIN,
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),graph_sha256=sha256(graph).hexdigest(),
        frozen_teacher_sha256=sha256(prev).hexdigest(),teacher_weights=boot,
        sources=SOURCES,tape_masks=MASKS,heads=heads,exposures=exposures,held_pass=enough))
    print({k:v["held"] for k,v in heads.items()},enough,flush=True)
if __name__=="__main__":main()
