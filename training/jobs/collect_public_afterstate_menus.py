"""Freeze a balanced, multi-family census and matched-future plan before labels."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from collect_search_teacher import init
from fit_dense_value import CONTROL,PIN
from planning_certified_finish import initial,score
from planning_economy_beam import access
from planning_v2 import production
from simulator import COSTS,available_road_sites,bank_rate
from train_coverage_first_rank import source,packed,write_raw
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_project_menu_rank import min_deficit,pay

FAMILIES=("point","road","buy","bank","end")
KINDS=("city","settlement",*FAMILIES[1:])
BANDS=("3-4","5-7")
QUOTA={"fit":10,"hold":8}
TAPES=6
BUILD=("city","settlement","road","buy")
STATE=("score","production","settlement_sites","road_sites","cards","discard_excess","port_discount",
       *("supply_"+str(j) for j in range(5)),*("cards_"+str(j) for j in range(5)),
       *("eligible_"+k for k in BUILD),*("gap_"+k for k in BUILD),*("funded_"+k for k in BUILD))
FEATURES=("turn","highest_rival_points","other_cards_total",
          *("source_"+k for k in STATE),*("delta_"+k for k in STATE),
          *("newly_funded_"+k for k in BUILD),*("complete_"+k for k in BUILD),
          *("action_"+k for k in KINDS),"incumbent_score_gap")


def family(kind):
    return "point" if kind in ("city","settlement") else kind


def stable(*args):
    return sha256(json.dumps(args,separators=(",",":")).encode()).hexdigest()


def state(v,s,bought=False):
    p=v.seat
    b,r,h=s.buildings,s.roads,s.hand
    income=tuple(production(v.board,b,v.robber)[p])
    sites=access(b,r,p)
    roads=available_road_sites(b,r,p)
    eligible=(int((p,1) in b and b.count((p,2))<4),int(bool(sites)),int(bool(roads)),
              int(v.development_remaining>int(bought)))
    gaps=tuple(min_deficit(h,COSTS[k]) for k in BUILD)
    funded=tuple(int(ok and gap==0) for ok,gap in zip(eligible,gaps,strict=True))
    return (score(s,p),sum(income),len(sites),len(roads),sum(h),max(0,sum(h)-7),
            sum(4-bank_rate(v.board.ports,b,p,j) for j in range(5)),*income,*h,*eligible,*gaps,*funded)


def menu(bot,v,a,step):
    players=v.scores
    own=players[v.seat]
    if (v.phase!="main" or v.offer is not None or a.kind not in KINDS
        or not 3<=own<=7 or max(players)>=9 or a not in v.actions):
        return None
    legal=[b for b in v.actions if b.kind in KINDS]
    if len({family(b.kind) for b in legal})<2:
        return None
    scores={b:bot.score(v,b) for b in legal}
    if max(scores.values())>=100:
        return None
    selected=[a]
    root=initial(v)
    before=state(v,root)
    head=[v.turn/100,max(s for j,s in enumerate(players) if j!=v.seat)/10,
          sum(s for j,s in enumerate(v.hand_sizes) if j!=v.seat)/30]
    for k in FAMILIES:
        pool=[b for b in legal if family(b.kind)==k and k!=family(a.kind)]
        if pool:
            selected.append(max(pool,key=lambda b:(scores[b],b.kind,b.args)))
    actions=[]
    for b in selected:
        node=root if b.kind=="end" else pay(v,root,b)
        after=state(v,node,b.kind=="buy")
        if after[0]>=10:
            return None
        opened=[int(x==0 and y==1 and b.kind!="end")
                for x,y in zip(before[-4:],after[-4:],strict=True)]
        actions.append({"move":packed(b),"x":[*head,*before,*(y-x for x,y in zip(before,after,strict=True)),
                        *opened,*(int(b.kind==k) for k in BUILD),*(int(b.kind==k) for k in KINDS),
                        (scores[b]-scores[a])/10]})
    return {"step":step,"turn":v.turn,"band":BANDS[own>=5],"actions":actions}


def census_job(args):
    seed,order,seat,strict=args
    identity=dict(seed=seed,order=order,seat=seat,strict=strict)
    sim=source(*args)
    candidates={}
    for step in range(20000):
        if sim.game.winner is not None:
            return {**identity,"slots":{k:v[1] for k,v in sorted(candidates.items())}}
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and not prior and not locked(bot) and (p:=menu(bot,v,a,step)) is not None:
            kinds=[family(q["move"][0]) for q in p["actions"]]
            token={"step":step,"families":kinds,"menu_sha256":stable(p)}
            for target in kinds[1:]:
                slot=f"{p['band']}:{target}"
                key=stable(*args,slot,step)
                if slot not in candidates or key<candidates[slot][0]:
                    candidates[slot]=(key,token)
        sim.advance(a)
    raise RuntimeError("Unfinished census")


def schedule(census):
    slots=[f"{b}:{k}" for b in BANDS for k in FAMILIES]
    counts={}
    planned={}
    for fold,rows in census.items():
        counts[fold]={}
        planned[fold]=[]
        for strict in (False,True):
            pools={s:[r for r in rows if r["strict"]==strict and s in r["slots"]] for s in slots}
            counts[fold][str(strict).lower()]={s:len(rs) for s,rs in pools.items()}
            used=set()
            rotations=defaultdict(set)
            taken=Counter()
            order=sorted(slots,key=lambda s:(len(pools[s]),s))
            # Round-robin scarce cells first; prefer new board/seats/orders within each cell.
            for _ in range(QUOTA[fold]):
                for s in order:
                    pool=[r for r in pools[s] if (r["seed"],r["seat"]) not in used]
                    if not pool:
                        continue
                    def key(r):
                        z=rotations[s]
                        return (("board",r["seed"]) in z,("seat",r["seat"]) in z,
                                ("order",r["order"]) in z,stable(fold,s,r["seed"],r["seat"],strict))
                    r=min(pool,key=key)
                    used.add((r["seed"],r["seat"]))
                    rotations[s].update((("board",r["seed"]),("seat",r["seat"]),("order",r["order"])))
                    planned[fold].append({k:r[k] for k in ("seed","order","seat","strict")}|
                                         {"slot":s,**r["slots"][s]})
                    taken[s]+=1
    return counts,planned


def replay(r):
    sid=(r["seed"],r["order"],r["seat"],r["strict"])
    sim=source(*sid)
    for step in range(r["step"]+1):
        if sim.game.winner is not None:
            raise ValueError("Source ended before frozen decision")
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if step<r["step"]:
            sim.advance(a)
    if v.seat!=r["seat"] or prior or locked(bot):
        raise ValueError("Frozen intervention lost legality guard")
    p=menu(bot,v,a,step)
    if p is None or stable(p)!=r["menu_sha256"]:
        raise ValueError("Exact menu and features did not replay")
    for i in p["actions"]:
        sim.game.validate(next(b for b in v.actions if packed(b)==i["move"]))
    return sim,p


def expand(r):
    _,p=replay(r)
    tid=((r["seed"]*4+r["seat"])*20000+r["step"])*16
    return {**r,"position":p,"tapes":list(range(tid,tid+TAPES))}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=33747000)
    p.add_argument("--boards",type=int,default=36)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<1000 or a.boards%6:
        p.error("Use complete six-board order rotations")
    docs=Path("docs")
    models={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champion=(docs/models[CONTROL]["path"]).read_bytes()
    graph=(docs/models["graph-imitation"]["path"]).read_bytes()
    if sha256(champion).hexdigest()!=PIN:
        raise ValueError("Wrong incumbent")
    metadata={"seed":a.seed,"boards":a.boards,"tapes":TAPES,"champion":CONTROL,"champion_sha256":PIN,
              "graph_sha256":sha256(graph).hexdigest(),
              "simulator_sha256":sha256(Path("simulator.py").read_bytes()).hexdigest(),
              "source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
              "base":check_output(["git","rev-parse","HEAD"],text=True).strip(),"features":FEATURES}
    census={}
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champion),graph)) as pool:
        for fold,shift in (("fit",0),("hold",2000)):
            jobs=[(a.seed+shift+i,i%6,seat,strict) for i in range(a.boards) for strict in (False,True) for seat in range(4)]
            census[fold]=[]
            for i,row in enumerate(pool.map(census_job,jobs),1):
                census[fold].append(row)
                if i%48==0:
                    print("census",fold,i,"of",len(jobs),flush=True)
        counts,selected=schedule(census)
        print("replay selected", {k:len(v) for k,v in selected.items()},flush=True)
        menus={k:list(pool.map(expand,r)) for k,r in selected.items()}
    save(a.output,dict(meta=metadata,counts=counts,selected={k:len(v) for k,v in selected.items()},
        census_sha256=write_raw(a.output.with_suffix(".census.json.gz"),census),
        menu_sha256=write_raw(a.output.with_suffix(".menus.json.gz"),menus),terminal_labels=0))
    print("done",flush=True)


if __name__=="__main__":
    main()
