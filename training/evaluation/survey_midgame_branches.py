"""Find high-coverage midgame decisions worth training on untouched boards."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean,stdev
from subprocess import check_output

from run import Simulation
from train_port_bridge import init,CONTROL,PIN
from train_discard_horizon import seats_for
import validate_strong as standard
from simulator import longest_road

DIRS=(("end","bank"),("end","buy"),("buy","end"),("buy","bank"),
      ("road","end"),("bank","end"),("city","buy"),("settlement","buy"))
PANELS={"fit_mixed":(16810000,36,False),"fit_strict":(16811000,36,True),
        "held_mixed":(16814000,36,False),"held_strict":(16815000,36,True)}
TAPE_MASKS=(0x56233571,0x45B31AA5)


def direction(i,p,strict):
    # Rotate across boards and seats without using results or game state.
    return DIRS[(4*i+p+3*strict)%len(DIRS)]


def snapshot(sim):
    memo={}
    for b in sim.bots:
        m=getattr(getattr(b,"bot",b),"model",None)
        if m is not None:memo[id(m)]=m
    return deepcopy(sim,memo)


def choose_alternative(bot,v,kind):
    acts=[a for a in v.actions if a.kind==kind]
    if not acts:return None
    lengths=tuple(longest_road(v.buildings,v.roads,i) for i in range(4)) if kind=="road" else None
    return max(acts,key=lambda a:(bot.score(v,a,lengths),repr(a.args)))


def branch(start,action,seed,focal):
    sim=snapshot(start)
    game=sim.game
    rng=Random(seed)
    game.dice=iter(tuple(rng.randint(1,6)+rng.randint(1,6) for _ in range(2000)))
    first=game.turn
    earlier=len(game.events)
    sim.game.validate(action)
    sim.advance(action)
    near=None
    for _ in range(20000):
        if near is None and (game.turn>=first+8 or game.winner is not None):
            event=game.events[earlier:]
            near={
                "points_built":sum(e.kind=="build" and e.data[0]==focal and
                                   e.data[1] in ("city","settlement") for e in event),
                "paid_roads":sum(e.kind=="build" and e.data[0]==focal and
                                 e.data[1]=="road" and any(e.data[3]) for e in event),
                "development":sum(e.kind=="buy" and e.data[0]==focal for e in event),
                "maritime":sum(e.kind=="bank_trade" and e.data[0]==focal for e in event),
                "focal_points":game.score(focal,True),
            }
        if game.winner is not None:
            return [int(game.winner==focal),game.winner,game.turn,near]
        b,v=sim.decision();sim.advance(b.choose(v))
    raise RuntimeError("Unfinished branch")


def play(job):
    i,seed,focal,strict,cfg=job
    want=direction(i,focal,strict)
    sim=Simulation(seed,seats_for(cfg,seed,focal,standard.ORDERS[i%6],strict),resource_observers=True)
    game=sim.game
    random=Random(seed*4+focal+0x1A1271)
    exposures=Counter()
    protected=0
    number=0
    saved=None
    seen=set()
    ordinary=0
    for _ in range(20000):
        if game.winner is not None:break
        b,v=sim.decision()
        focal_main=(v.seat==focal and v.phase=="main" and v.offer is None and 8<=v.turn and
                    3<=v.scores[focal]<=7 and max(v.scores)<9)
        queued=focal_main and bool(b.cert_queue and b.cert_turn==v.turn and b.cert_queue[0] in v.actions)
        a=b.choose(v)
        if focal_main:
            ordinary+=1
            if queued or b.last_certificate or b.last_winning_quote:
                protected+=1
            else:
                legal={x.kind for x in v.actions if x.kind not in ("offer","counter")}
                for src,target in DIRS:
                    key=(src,target)
                    marker=(v.turn,key)
                    if a.kind!=src or target not in legal or marker in seen:continue
                    seen.add(marker)
                    exposures[":".join(key)]+=1
                    if key==want:
                        number+=1
                        if random.randrange(number)==0:
                            alt=choose_alternative(b,v,target)
                            sim.game.validate(alt)
                            saved=(snapshot(sim),a,alt,[v.turn,list(v.scores),v.hand,v.bank,sorted(legal)])
        sim.advance(a)
    else:raise RuntimeError("Unfinished source")
    result=dict(seed=seed,focal=focal,strict=strict,assigned=":".join(want),
                focal_main_decisions=ordinary,protected=protected,opportunities=dict(exposures),
                assigned_opportunities=number,source_won=game.winner==focal)
    if saved:
        s,a,b,context=saved
        tapes=[(seed*4+focal)^m for m in TAPE_MASKS]
        result["case"]=dict(context=context,champion=[a.kind,a.args],alternative=[b.kind,b.args],
                            tapes=[[t,branch(s,a,t,focal),branch(s,b,t,focal)] for t in tapes])
    return result


def effect(rows,key):
    samples=[r for r in rows if r["assigned"]==key and "case" in r]
    strata=defaultdict(list)
    t=[0]*len(TAPE_MASKS)
    wins=[0,0]
    point_delta=0
    for r in samples:
        delta=[]
        for j,(_,base,alternative) in enumerate(r["case"]["tapes"]):
            point_delta+=alternative[3]["points_built"]-base[3]["points_built"]
            wins[0]+=base[0];wins[1]+=alternative[0]
            x=alternative[0]-base[0]
            t[j]+=x
            delta.append(x)
        strata[r["seed"]].extend(delta)
    values=[mean(a) for a in strata.values()]
    m=mean(values) if values else 0.
    width=1.96*stdev(values)/(len(values)**.5) if len(values)>1 else 1.
    return dict(cases=len(samples),boards=len(values),reference_wins=wins[0],alternate_wins=wins[1],
                gain=m,ci95=[m-width,m+width],tape_net_wins=t,near_point_build_delta=point_delta,
                exposed=sum(r["opportunities"].get(key,0) for r in rows))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    root=Path(__file__).resolve().parents[2]
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes()
    assert sha256(raw).hexdigest()==PIN
    cfg=json.loads(raw)
    roster={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    rows={}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
            initargs=(str(a.pages/"runtime"),cfg,graph)) as pool:
        for k,(start,n,strict) in PANELS.items():
            jobs=[(i,start+i,focal,strict,cfg) for i in range(n) for focal in range(4)]
            rows[k]=list(pool.map(play,jobs,chunksize=2))
            print(k,"covered",sum("case" in r for r in rows[k]),flush=True)
    effects={k:{":".join(d):effect(v,":".join(d)) for d in DIRS} for k,v in rows.items()}
    def fit_key(k):
        m,s=(effects[name][k] for name in ("fit_mixed","fit_strict"))
        return (.65*m["gain"]+.35*s["gain"])*min(m["exposed"],s["exposed"])
    names=[":".join(k) for k in DIRS]
    eligible=[k for k in names if all(effects[m][k]["cases"]>=8 and
                effects[m][k]["gain"]>0 and min(effects[m][k]["tape_net_wins"])>=0
                for m in ("fit_mixed","fit_strict"))]
    lead=max(eligible,key=fit_key) if eligible else None
    held=bool(lead and all(effects[m][lead]["cases"]>=8 and effects[m][lead]["gain"]>0 and
                         min(effects[m][lead]["tape_net_wins"])>=0 for m in ("held_mixed","held_strict")))
    blob=gzip.compress(json.dumps(rows,sort_keys=True,separators=(",",":")).encode(),mtime=0)
    out=a.output.with_suffix(".boards.json.gz")
    out.write_bytes(blob)
    result=dict(experiment="Midgame intervention opportunity survey, not a promotable policy",
                decision="replicated direction, candidate policy still untested" if held else
                         "no decision family replicated across both opponent regimes",
                incumbent=CONTROL,incumbent_config_sha256=PIN,
                simulator_sha256=sha256((root/"simulator.py").read_bytes()).hexdigest(),
                graph_sha256=sha256(graph).hexdigest(),
                revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                ruleset="classic-knight-preroll-v1",panels=PANELS,directions=DIRS,
                design="Random reservoir sample per assigned direction, at most one per source game; exposures count first eligible direction per turn; only exact ordinary atomic legal moves; no source-state offer placeholders; fitted direction selected on fit only",
                paired_dice="Two independent matched IID dice tapes per case; terminal outcomes with frozen continuations; board-cluster descriptive CI",
                fit_lead=lead,replicated=held,per_direction=effects,
                source_games=sum(map(len,rows.values())),
                branch_games=sum("case" in r for v in rows.values() for r in v)*4,
                gzip_sha256=sha256(blob).hexdigest(),raw_name=out.name)
    a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(result["decision"],result["fit_lead"],flush=True)


if __name__=="__main__":main()
