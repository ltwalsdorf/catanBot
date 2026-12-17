"""Find confirmed two-action disagreements before spending on matched rollouts."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from collect_turn_plan_rank import init, replay, POINT, TAPES
from fit_dense_value import CONTROL, PIN
from run import Simulation
from simulator import Action
import train_discard_horizon as core
from train_planning_v2 import save
import validate_strong as standard

SEED=31147000
FAMILIES=("bank_point","road_point","port_bank","bank_road")
FIRST=("bank","road","settlement","bank")
COMPACT=(*FAMILIES,"own_vp","rival_vp","hand","turn","score_first","score_second",
         "score_anchor","bank_discount","road_gain","next_is_build","next_is_end")


def second_moves(g,after,first,family,before):
    br=after.game
    seat=g.actor
    if family in ("bank_point","road_point"):
        return [(a,0,0) for a in br.legal_actions() if a.kind in POINT and a not in before]
    if family=="port_bank":
        return [(a,g.rate(seat,a.args[0])-br.rate(seat,a.args[0]),0) for a in br.legal_actions()
                if a.kind=="bank" and g.rate(seat,a.args[0])>br.rate(seat,a.args[0])]
    baseline=br.longest_road(seat)
    ans=[]
    for a in br.legal_actions():
        if a.kind!="road" or a in before:
            continue
        c=deepcopy(br)
        c.step(a)
        gain=c.longest_road(seat)-baseline
        if gain>0:
            ans.append((a,0,gain))
    return ans


def fork(sim):
    memo={}
    for b in sim.bots:
        model=getattr(getattr(b,"bot",b),"model",None)
        if model is not None:
            memo[id(model)]=model
    return deepcopy(sim,memo)


def nominate(sim,b,v,anchor,family,counts):
    g=sim.game
    before=set(v.actions)
    firsts=sorted(((b.score(v,a),a) for a in v.actions if a.kind==FIRST[FAMILIES.index(family)]),
                  key=lambda row:(-row[0],row[1].args))
    candidates=[]
    for q,first in firsts[:6]:
        if q>=100:
            continue
        s=fork(sim)
        s.advance(first)
        if s.game.winner is not None or s.game.actor!=v.seat or s.game.turn!=v.turn:
            continue
        options=second_moves(g,s,first,family,before)
        if not options:
            continue
        bot,w=s.decision()
        locked=bool(bot.cert_queue)
        natural=bot.choose(w)
        if locked or bot.last_certificate or bot.last_winning_quote:
            counts["protected"]+=1
            continue
        for second,discount,road_gain in options:
            if second==natural:
                counts["agree"]+=1
                continue
            p=bot.score(w,second)
            if p>=100:
                continue
            counts["disagree"]+=1
            x=[float(k==family) for k in FAMILIES]
            x.extend([v.scores[v.seat]/10,max(x for i,x in enumerate(v.scores) if i!=v.seat)/10,
                sum(v.hand)/12,v.turn/60,q/10,p/10,b.score(v,anchor)/10,discount/2,road_gain/2,
                float(natural.kind in ("road","settlement","city","buy")),float(natural.kind=="end")])
            candidates.append((p,q,first,second,x,natural))
    return max(candidates,key=lambda r:(r[0],r[1])) if candidates else None


def job(j):
    seed,i,seat,strict,matched=j
    order=i%6
    family=FAMILIES[(i//6+seat+order)%4]
    minimum=(8,16,24,32)[(i//6+seat)%4]
    counts=Counter()
    sim=Simulation(seed,core.seats_for(core._INCUMBENT,seed,seat,standard.ORDERS[order],strict),
                  resource_observers=True)
    row=dict(seed=seed,seat=seat,strict=strict,order=order,family=family,minimum=minimum,
             fold="held" if (i//6)%4==3 else "development",position=None,counts=counts)
    for _ in range(20000):
        if sim.game.winner is not None:
            return row
        b,v=sim.decision()
        locked=bool(b.cert_queue) if v.seat==seat else False
        a=b.choose(v)
        if (row["position"] is None and v.seat==seat and v.turn>=minimum and v.phase=="main"
            and v.offer is None and max(v.scores)<9 and v.scores[seat]>=3 and not locked
            and not b.last_certificate and not b.last_winning_quote and
            a.kind in ("road","bank","city","settlement","buy","end")):
            counts["scanned"]+=1
            plan=nominate(sim,b,v,a,family,counts)
            if plan:
                _,_,first,second,x,natural=plan
                keys=[((seed*4+seat)*1024+v.turn)*16+k for k in range(TAPES)]
                arms={}
                cache={}
                for name,seq in (("incumbent",(a,)),("first_only",(first,)),("macro",(first,second))):
                    if seq not in cache:
                        cache[seq]=[replay(sim,seat,seq,k) for k in keys]
                    arms[name]=dict(plan=[(m.kind,m.args) for m in seq],labels=cache[seq])
                if any(z["second"]!=(natural.kind,natural.args) for z in arms["first_only"]["labels"]):
                    raise ValueError("Disagreement snapshot did not match terminal replay")
                row["position"]=dict(turn=v.turn,features=x,arms=arms)
                if matched:
                    flipped={}
                    for name,arm in arms.items():
                        first_moves=tuple(Action(k,args) for k,args in arm["plan"])
                        if (not strict,first_moves) not in cache:
                            cache[not strict,first_moves]=[replay(sim,seat,first_moves,k,strict=not strict) for k in keys]
                        flipped[name]=dict(plan=arm["plan"],labels=cache[not strict,first_moves])
                    if any(z["second"]!=(natural.kind,natural.args) for z in flipped["first_only"]["labels"]):
                        raise ValueError("Immediate focal natural move changed across regimes")
                    row["position"]["flipped"]=flipped
        sim.advance(a)
    raise RuntimeError("Incomplete source")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--matched",action="store_true")
    a=p.parse_args()
    d=Path("docs")
    ids={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    champ=(d/ids[CONTROL]["path"]).read_bytes()
    graph=(d/ids["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:
        raise ValueError("Unexpected incumbent")
    jobs=([(a.seed+i,i,s,bool((i//6+i%6)%2),True) for i in range(48) for s in range(4)] if a.matched else
          [(a.seed+1000*int(strict)+i,i,s,strict,False) for strict in (False,True) for i in range(48) for s in range(4)])
    rows=[]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(d/"runtime"),json.loads(champ),graph)) as ex:
        for row in ex.map(job,jobs,chunksize=1):
            rows.append(row)
            if len(rows)%48==0:
                print(len(rows),"/",len(jobs),flush=True)
    z=a.output.with_suffix(".labels.json.gz")
    with z.open("wb") as raw,gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as out:
        out.write(json.dumps(rows,sort_keys=True,separators=(",",":")).encode())
    groups={}
    for r in rows:
        k="/".join((r["fold"],"strict" if r["strict"] else "ordinary",r["family"]))
        counts=groups.setdefault(k,Counter())
        counts.update(r["counts"])
        counts.update(dict(scheduled=1,realized=int(r["position"] is not None)))
    report=dict(seed=a.seed,design="matched-regimes-v1" if a.matched else "disagreement-v1",tapes=TAPES,features=COMPACT,groups=groups,
                source_games=len(rows),champion_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
                head=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
                dataset_sha256=sha256(z.read_bytes()).hexdigest())
    save(a.output,report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()
