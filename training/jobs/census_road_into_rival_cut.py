"""Find real legal road–settlement packages that cut a leading rival's trail."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
import gzip
import json

from board import EDGES, INCIDENT
from planning_certified_finish import advance, initial, score
from planning_economy_beam import access
from simulator import Action, COSTS, covers, longest_road
from census_contested_road_escape import pips
import train_coverage_first_rank as core
from train_expert_disagreement import locked
from train_graph_proposal_strata import setup
from train_planning_v2 import save

SEED=50847000
BOARDS=96
FLOOR=12
KEYS=("seed","order","seat","strict")
PRICE=tuple(a+b for a,b in zip(COSTS["road"],COSTS["settlement"],strict=True))
KINDS=("road","city","settlement","buy","bank","end")


def possible_points(v,root,edge):
    one=advance(root,v.seat,v.board,edge)
    return one,set(EDGES[edge.args[0]])&set(access(one.buildings,one.roads,v.seat))


def capture(bot,v,a,step,c):
    p=v.seat
    if (v.phase!="main" or v.offer is not None or a.kind not in KINDS or a not in v.actions
        or not 4<=v.scores[p]<=8 or max(v.scores)>=9 or not covers(v.hand,PRICE)
        or v.buildings.count((p,1))>=5):
        return None
    legal=[m for m in v.actions if m.kind=="road"]
    if not legal:
        return None
    c["can_pay_package"]+=1
    root=initial(v)
    old=set(access(v.buildings,v.roads,p))
    peak=max(v.scores[j] for j in range(4) if j!=p)
    cut_positions={x:tuple(j for j in range(4) if j!=p and (v.scores[j]==peak or v.road_award==j)
                           and sum(v.roads[e]==j for e in INCIDENT[x])>=2)
                   for r in legal for x in EDGES[r.args[0]] if x not in old}
    cut_positions={x:j for x,j in cut_positions.items() if j}
    if not cut_positions:
        return None
    c["public_cut_geometry"]+=1
    paths=[]
    for road in legal:
        one,sites=possible_points(v,root,road)
        for x in sorted(sites-old):
            place=Action("settlement",(x,))
            end=advance(one,p,v.board,place)
            paths.append((road,place,one,end,pips(v,x),cut_positions.get(x,())))
    if not any(z[-1] for z in paths):
        return None
    c["reachable_cut_geometry"]+=1
    # Never intervene if any paid package is itself a certified winning line.
    if any(max(score(o,p),score(e,p))>=10 for _,_,o,e,_,_ in paths):
        return None
    if any(bot.score(v,m)>=100 for m in v.actions if m.kind in KINDS):
        return None
    cuts=[]
    for road,place,one,end,quality,rivals in paths:
        for j in rivals:
            loss=longest_road(one.buildings,one.roads,j)-longest_road(end.buildings,end.roads,j)
            removed=one.road_holder==j and end.road_holder!=j
            if loss>=2 or (loss>0 and removed):
                cuts.append((int(removed),loss,quality,road,place,one,end,j))
    if not cuts:
        return None
    c["actual_cut"]+=1
    normal=[]
    for road,place,one,end,quality,rivals in paths:
        # Allow no rival trail cut in the control, including below the leader set.
        if any(j!=p and sum(v.roads[e]==j for e in INCIDENT[place.args[0]])>=2
               for j in range(4)):
            continue
        val=bot.score(v,road)
        normal.append((quality,val,-road.args[0],-place.args[0],road,place,one,end))
    if not normal:
        return None
    ordinary=max(normal)
    quality,val,_,_,road,place,one,end=ordinary
    close=[z for z in cuts if z[2]>=max(4,quality-2) and bot.score(v,z[3])>=bot.score(v,a)-8
           and score(z[6],p)>=score(end,p)]
    if not close:
        return None
    removed,loss,q,cr,cp,co,ce,j=max(close,key=lambda z:(*z[:3],bot.score(v,z[3]),-z[3].args[0],-z[4].args[0]))
    c["matched_quality"]+=1
    return dict(step=step,turn=v.turn,anchor=core.packed(a),kind="award" if removed else "trail",
                cut=[core.packed(cr),core.packed(cp)],plain=[core.packed(road),core.packed(place)],
                target=j,loss=loss,quality=[quality,q],scores=[score(end,p),score(ce,p)],
                first_move_diff=cr!=road,award_before=co.road_holder,award_after=ce.road_holder,
                x=[v.turn/100,v.scores[p]/10,v.scores[j]/10,q-quality,loss,
                   removed,int(cr!=road),(bot.score(v,cr)-val)/10])


def trace(keys):
    sim=core.source(*keys)
    first={}
    c=Counter()
    for i in range(20000):
        if sim.game.winner is not None:
            return {**dict(zip(KEYS,keys,strict=True)),"funnel":dict(c),"menus":first}
        b,v=sim.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==keys[2] and not guard and not locked(b):
            if (q:=capture(b,v,a,i,c)) is not None:
                first.setdefault(q["kind"],q)
        sim.advance(a)
    raise ValueError("Unfinished source")


def jobs():
    return [(SEED+i,i%6,p,s) for i in range(BOARDS) for p in range(4) for s in (False,True)]


def totals(rows):
    out={}
    for s in (False,True):
        rs=[r for r in rows if r["strict"]==s]
        c=Counter()
        for r in rs:
            c.update(r["funnel"])
        out[str(int(s))]=dict(games=len(rs),funnel=dict(c),
                             qualifying_games=sum(bool(r["menus"]) for r in rs),
                             qualifying_boards=len({r["seed"] for r in rs if r["menus"]}),
                             award_boards=len({r["seed"] for r in rs if "award" in r["menus"]}),
                             distinct_first_boards=len({r["seed"] for r in rs if
                                any(q["first_move_diff"] for q in r["menus"].values())}))
    return out


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    ap.add_argument("--audit",action="store_true")
    a=ap.parse_args()
    p=a.output
    raw=p.with_suffix(".raw.json.gz")
    ini,h=setup()
    for k,f in (("source",__file__),("exact_afterstate","planning_certified_finish.py")):
        h[k]=sha256(Path(f).read_bytes()).hexdigest()
    if a.audit:
        got=json.loads(p.read_bytes())
        rows=json.loads(gzip.decompress(raw.read_bytes()))
        assert got["pins"]==h and sha256(raw.read_bytes()).hexdigest()==got["raw"]
        assert [tuple(r[k] for k in KEYS) for r in rows]==jobs()
        assert totals(rows)==got["results"]
        core.core.init(*ini)
        replays=packages=0
        for s in (False,True):
            rs=[r for r in rows if r["strict"]==s]
            picks=([r for r in rs if r["menus"]][:3]+
                   [max(rs,key=lambda r:r["funnel"].get("reachable_cut_geometry",0))])
            for r in picks:
                keys=tuple(r[k] for k in KEYS)
                assert trace(keys)==r
                replays+=1
                for q in r["menus"].values():
                    for name in ("cut","plain"):
                        sim=core.source(*keys)
                        for i in range(q["step"]):
                            b,v=sim.decision()
                            sim.advance(b.choose(v))
                        for kind,args in q[name]:
                            b,v=sim.decision()
                            m=Action(kind,tuple(args))
                            assert v.turn==q["turn"] and v.seat==r["seat"] and m in v.actions
                            sim.advance(m)
                        packages+=1
        d=dict(passed=True,exact_replays=replays,legal_packages=packages,
               report_sha256=sha256(p.read_bytes()).hexdigest())
        save(p.with_suffix(".audit.json"),d)
        print(d)
        return
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=ini) as pool:
        rows=list(pool.map(trace,jobs(),chunksize=2))
    m=totals(rows)
    d=dict(seed=SEED,boards=BOARDS,pins=h,raw=core.write_raw(raw,rows),
           base=check_output(["git","rev-parse","HEAD"],text=True).strip(),results=m,
           board_floor=FLOOR,supported=all(z["qualifying_boards"]>=FLOOR for z in m.values()))
    save(p,d)
    print(d)


if __name__=="__main__":
    main()
