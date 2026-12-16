"""Causal phase screening of frozen graph-student placements and local controls."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from fit_dense_value import CONTROL,PIN
from planning_graph_phase import ARCH,BUCKETS,bucket,policy
from planning_graph_student import context,menu,value,vector
from run import Simulation
from survey_midgame_branches import snapshot,branch
from train_planning_v2 import save
import train_discard_horizon as runner
import validate_strong as standard

PANELS=((17687000,72,"fit","mixed"),(17688000,72,"fit","strict"),
        (17689000,48,"held","mixed"),(17690000,48,"held","strict"))
MASKS=(0x4C83B169,0x2819D35F)
GRAPH=LOCAL=None

def init(path,champ,graph,head,local):
    global GRAPH,LOCAL
    GRAPH,LOCAL=head,local
    runner.policy=policy
    runner.init(path,champ,graph)

def local_move(b,v,a):
    s=LOCAL
    pool=[(gap,c) for gap,c in menu(b,v,a) if gap>=-s["guard"]][:5]
    if not pool:return a
    x=context(v);base=value(s,vector(v,a,x))
    gain,c=max(((gap+s["mix"]*(value(s,vector(v,c,x))-base),c) for gap,c in pool),key=lambda z:z[0])
    return c if gain>s["floor"] else a

def collect(job):
    seed,i,p,fold,mode=job
    want=BUCKETS[(i//6+p+(mode=="strict"))%4]
    sim=Simulation(seed,runner.seats_for(GRAPH,seed,p,standard.ORDERS[i%6],mode=="strict"),resource_observers=True)
    game=sim.game
    rng=Random(seed*4+p+0x154A89)
    count=0;case=None
    for _ in range(20000):
        if game.winner is not None:break
        b,v=sim.decision()
        focal=v.seat==p
        if focal:b.student_off=False
        a=b.choose(v)
        if focal:
            b.student_off=True
            d=b.student_info
            if d:
                old,new,gain,size=d
                assert a==new
                a=old
                if new!=old and bucket(v,old)==want:
                    count+=1
                    if rng.randrange(count)==0:
                        local=local_move(b,v,old)
                        game.validate(new);game.validate(local)
                        case=(snapshot(sim),v.turn,old,new,local,gain,size)
        sim.advance(a)
    assert game.winner is not None
    row=dict(seed=seed,i=i,seat=p,order=i%6,fold=fold,mode=mode,bucket=want,opportunities=count)
    if case:
        base,t,a,g,l,margin,size=case
        outcomes=[]
        for mask in MASKS:
            tape=(seed*4+p)^mask
            out={m:branch(base,m,tape,p) for m in dict.fromkeys((a,g,l))}
            outcomes.append([tape,out[a],out[g],out[l]])
        row.update(turn=t,actions=[[x.kind,x.args] for x in (a,g,l)],strength=margin,alternatives=size,outcomes=outcomes)
    return row

def analyze(rows):
    had=[r for r in rows if "outcomes" in r]
    values=lambda i,j:[sum(r["outcomes"][t][i][0]-r["outcomes"][t][j][0] for r in had) for t in (0,1)]
    return dict(assigned=len(rows),realized=len(had),cells=len({(r["seat"],r["order"]) for r in had}),
           source_menu_changes=sum(r["opportunities"] for r in rows),
           local_deviated=sum(r["actions"][2]!=r["actions"][0] for r in had),
           local_differs_from_graph=sum(r["actions"][2]!=r["actions"][1] for r in had),
           graph_vs_champion=values(2,1),graph_vs_local=values(2,3),local_vs_champion=values(3,1))

def floors(results,fold):
    m,s=(results[fold+":"+r] for r in ("mixed","strict"))
    return (all(q["realized"]>=16 and q["cells"]>=9 and min(q["graph_vs_champion"])>=0
                and min(q["graph_vs_local"])>=0 for q in (m,s))
            and sum(m["graph_vs_champion"])>=2 and sum(m["graph_vs_local"])>=2)

def main():
    p=ArgumentParser(description=__doc__)
    for x in ("pages","output","data"):p.add_argument("--"+x,type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    cp=(a.pages/"models"/(CONTROL+".json")).read_bytes();assert sha256(cp).hexdigest()==PIN
    c=json.loads(cp)
    roster={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    old=Path("experiments/challengers/155/challenger-155-graph-student.json").read_bytes()
    d=json.loads(old)
    assert d["incumbent_config_sha256"]==PIN and d["graph_sha256"]==sha256(graph).hexdigest()
    proposal=d["fit_configs"]["relation-low"]
    local={**d["fit_configs"]["local"]["graph_student"],"mix":proposal["graph_student"]["mix"]}
    jobs=[(seed+i,i,j,fold,rg) for seed,n,fold,rg in PANELS for i in range(n) for j in range(4)]
    raw=json.loads(a.data.read_text()) if a.data.exists() else {}
    todo=[z for z in jobs if f"{z[0]}:{z[2]}" not in raw]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),c,graph,proposal,local)) as pool:
        for i,row in enumerate(pool.map(collect,todo,chunksize=2),1):
            raw[f'{row["seed"]}:{row["seat"]}']=row
            if i%96==0:
                save(a.data,raw)
                print("Completed source games",len(raw),"/",len(jobs),flush=True)
    save(a.data,raw)
    rows=[raw[f"{seed}:{seat}"] for seed,_,seat,_,_ in jobs]
    s={}
    for name in BUCKETS:
        s[name]={}
        for start,n,fold,mode in PANELS:
            subset=[r for r in rows if (r["bucket"],r["fold"],r["mode"])==(name,fold,mode)]
            counts=Counter((r["seat"],r["order"]) for r in subset)
            assert len(counts)==24 and set(counts.values())=={n//24}
            s[name][fold+":"+mode]=analyze(subset)
    fitted=[x for x in BUCKETS if floors(s[x],"fit")]
    winner=max(fitted,key=lambda x:sum(s[x]["fit:mixed"]["graph_vs_champion"])) if fitted else None
    pass_held=winner is not None and floors(s[winner],"held")
    candidate={**proposal,"architecture":ARCH,"graph_phases":[winner]} if pass_held else None
    save(a.output,dict(experiment=156,incumbent=CONTROL,incumbent_config=c,incumbent_config_sha256=PIN,
        graph_sha256=sha256(graph).hexdigest(),previous_report_sha256=sha256(old).hexdigest(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),ruleset="classic-knight-preroll-v1",
        candidate=candidate,proposal=proposal,local=local,sources=PANELS,tapes=MASKS,summary=s,
        fitted=fitted,frozen_bucket=winner,held_pass=pass_held,
        no_promotion_reason=None if pass_held else "no phase passed replicated fit and untouched causal criteria"))
    print(s,"selected",winner,"held pass",pass_held,flush=True)
if __name__=="__main__":main()
