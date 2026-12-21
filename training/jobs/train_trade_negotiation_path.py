"""Fit trade response rankers on actor-visible negotiation paths."""
import argparse
from collections import Counter
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from simulator import Action
from train_incoming_response_rank import realize
from train_offer_public_race_rank import branch as trade_branch
from train_substitute_counter_rank import freeze
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_recent_pooled_economic_rank import memory,dice,sampled_future
import train_graph_proposal_strata as fw

core=fw.ref.core
KEYS=fw.KEYS
SEED=49447000
BOARDS=72
QUOTA={"fit":16,"hold":14}
TAPES={"fit":8,"hold":8}
MARGIN=.04


def route_features(events,live):
    """Summarize visible public negotiation since maker rolled; no inferred inventory."""
    quotes=[]
    denials=Counter()
    targets=set()
    settlements=0
    separate=0
    for e in reversed(events):
        if e.kind=="roll" and e.data[0]==live.maker:
            break
        if e.kind in ("offer","counter","trade"):
            o=e.data[0]
            if e.kind=="trade":
                settlements+=int(o.maker==live.maker or o.target==live.maker)
                separate+=1
            elif o.maker==live.maker:
                quotes.append(o)
                targets.add(o.target)
        elif e.kind=="reject":
            denials[e.data[0]]+=1
    # The live quote is often a broadcast retarget with no new offer event.
    # Remove only the live terms' newest emitted quote from prior quotes.
    if quotes and (quotes[0].give,quotes[0].take)==(live.give,live.take):
        quotes.pop(0)
    exact=sum((o.give,o.take)==(live.give,live.take) for o in quotes)
    same=[o for o in quotes if o.take==live.take]
    overlap=max((sum(min(a,b) for a,b in zip(o.take,live.take,strict=True)) for o in quotes),default=0)
    best=max((sum(o.give) for o in same),default=sum(live.give))
    return [min(5,len(quotes))/5,min(5,len(same))/5,min(5,exact)/5,
            overlap/5,(best-sum(live.give))/5,len(targets-{live.target})/3,
            min(5,sum(denials.values()))/5,min(5,denials[live.target])/5,
            min(3,settlements)/3,min(5,separate)/5]


def capture(s,bot,v,a,i):
    if v.offer is None or v.turn%4!=v.offer.maker or not 3<=v.scores[v.seat]<=8:
        return None
    choices=realize(bot,v,a,{},i)
    if not choices:
        return None
    q=next(iter(choices.values()))
    events=s.game.view(0,seat=v.seat).events
    extra=route_features(events,v.offer)
    if not any(extra):
        return None
    return dict(q,extended=q["x"]+extra)


def census(keys):
    s=core.source(*keys)
    p=None
    funnel=Counter()
    for i in range(20000):
        if s.game.winner is not None:
            break
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and not guard and not locked(bot):
            if v.offer is not None and v.offer.target==v.seat:
                funnel["incoming"]+=1
                if v.turn%4==v.offer.maker and 3<=v.scores[v.seat]<=8:
                    funnel["maker_turn_and_points"]+=1
                    if realize(bot,v,a,{},i):
                        funnel["literal_two_way"]+=1
                        ev=s.game.view(0,seat=v.seat).events
                        x=route_features(ev,v.offer)
                        funnel["observable_path"]+=int(any(x))
            p=capture(s,bot,v,a,i)
            if p:
                break
        s.advance(a)
    else:
        raise ValueError("Unfinished census")
    return {**dict(zip(KEYS,keys,strict=True)),"menus":{"economic":p} if p else {},"funnel":dict(funnel)}


def branch(sim,a,key,p,maker):
    result=trade_branch(sim,a,key^0x856205,p,maker)
    # Terminal outcome, terminal turn, and exact negotiation closure.
    return result[:3]


def labels(job):
    r,n=job
    p=r["position"]
    s=core.source(*(r[k] for k in KEYS))
    for i in range(p["step"]+1):
        bot,v=s.decision()
        before=locked(bot)
        a=bot.choose(v)
        if i!=p["step"]:
            s.advance(a)
    if v.seat!=r["seat"] or before or locked(bot) or capture(s,bot,v,a,i)!=p:
        raise ValueError("Wrong natural prefix")
    opts=[Action(k,freeze(z)) for k,z in p["actions"]]
    k=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(k*16,k*16+n))
    outcomes=[[branch(s,m,x,r["seat"],p["offer"][0]) for m in opts] for x in tapes]
    return dict(r,position=dict(p,tapes=tapes,rollouts=outcomes))


def fit_heads(data):
    ext=[{"position":dict(r["position"],x=r["position"]["extended"])} for r in data]
    return dict(base=fit(data),route=fit(ext))


def metrics(data,heads):
    result={}
    for strict in (False,True):
        p=[r["position"] for r in data if r["strict"]==strict]
        base=[predict(heads["base"],x["x"]) for x in p]
        use={i for i,x in enumerate(p) if predict(heads["route"],x["extended"])>=MARGIN}
        matched=set(sorted(range(len(p)),key=lambda i:(-base[i],i))[:len(use)])
        c=Counter()
        for i,x in enumerate(p):
            pick=dict(anchor=False,always=True,base=base[i]>=MARGIN,route=i in use,matched=i in matched)
            c["menus"]+=1
            for k,b in pick.items():
                c[k+"_edits"]+=int(b)
            for j,y in enumerate(x["rollouts"]):
                c["pairs"]+=1
                known=all(z[2] is not None for z in y)
                c["closure_pairs"]+=int(known)
                for k,b in pick.items():
                    c[k]+=y[int(b)][0]
                    if known:
                        c[k+"_closed"]+=y[int(b)][2]
                c["route_"+("first" if j<len(x["rollouts"])//2 else "second")]+=y[int(pick["route"])][0]-y[0][0]
        result[str(int(strict))]=dict(c)
    return result


def gate(m):
    return all(c["route_edits"]>=4 and c["route"]>=max(c[k] for k in ("anchor","always","base","matched"))+2
               and min(c["route_first"],c["route_second"])>=0 for c in m.values())


def sum_funnel(rows,strict):
    c=Counter()
    for r in rows:
        if r["strict"]==strict:
            c.update(r["funnel"])
    return c


def configure():
    fw.SEED=SEED
    fw.BOARDS=BOARDS
    fw.BUCKETS=("economic",)
    fw.QUOTA=QUOTA


def setup():
    init,pins=fw.setup()
    pins["framework"]=pins.pop("job")
    pins["job"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return init,pins


def main():
    configure()
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    p=a.output
    p.parent.mkdir(parents=True,exist_ok=True)
    init,pins=setup()
    out=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),seed=SEED,boards=BOARDS,
             quota=QUOTA,tapes=TAPES,files={},coverage={},pins=pins,gate=False)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for k in ("fit","hold"):
            rows=list(pool.map(census,fw.jobs(k),chunksize=3))
            out["coverage"][k]=fw.coverage(rows)
            out["files"][k+"_census"]=core.write_raw(p.with_suffix(f".{k}-census.json.gz"),rows)
            chosen=fw.select(rows,k)
            out.setdefault("funnel",{})[k]={str(int(strict)):dict(sum_funnel(rows,strict)) for strict in (False,True)}
            print(k,out["coverage"][k],out["funnel"][k],len(chosen),flush=True)
            if not chosen:
                out["decision"]="Insufficient independent menus"
                break
            data=list(pool.map(labels,((r,TAPES[k]) for r in chosen)))
            out["files"][k+"_labels"]=core.write_raw(p.with_suffix(f".{k}-labels.json.gz"),data)
            if k=="fit":
                model=fit_heads(data)
                m=p.with_suffix(".model.json")
                save(m,model)
                out["files"]["model"]=sha256(m.read_bytes()).hexdigest()
            out[k]=metrics(data,model)
            print(k,out[k],flush=True)
            if k=="hold":
                out["gate"]=gate(out[k])
                out["decision"]="Queue 1,008-game prospective comparison" if out["gate"] else "No advancement from paired diagnostic"
    save(p,out)


if __name__=="__main__":
    main()
