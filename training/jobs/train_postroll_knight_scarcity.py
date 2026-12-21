"""Fit post-roll Knight timing with relative rival production scarcity."""
import argparse
from collections import Counter
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from simulator import Action,Game,bank_rate
from board import TILES
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_recent_pooled_economic_rank import memory,dice,sampled_future
import train_graph_proposal_strata as fw

core=fw.ref.core
KEYS=fw.KEYS
SEED=49147000
BOARDS=72
QUOTA={"fit":14,"hold":12}
TAPES={"fit":8,"hold":8}
MARGIN=.04


KNIGHT=Action("knight")
END=Action("end")


def production(v):
    tile_pips=[]
    for tile,number in enumerate(v.board.numbers):
        claims=[0]*4
        weight=max(0,6-abs(7-(number or 0)))
        for q in TILES[tile]:
            building=v.buildings[q]
            if building is not None:
                owner,level=building
                claims[owner]+=level*weight
        tile_pips.append(claims)
    totals=[[0]*5 for _ in range(4)]
    for tile,claims in enumerate(tile_pips):
        if any(claims):
            res=v.board.resources[tile]
            for owner,pips in enumerate(claims):
                totals[owner][res]+=pips
    return tile_pips,totals


def capture(s,v,a,i):
    if a not in (KNIGHT,END) or KNIGHT not in v.actions or END not in v.actions:
        return None
    p=v.seat
    if not 4<=v.scores[p]<=8 or v.robber<0:
        return None
    knights=list(v.knights_played)
    knights[p]+=1
    if Game.award(knights,3,v.army_award)!=v.army_award:
        return None
    # Preview exactly the incumbent's first robber choice without executing it.
    fork=deepcopy(s,memory(s))
    fork.advance(KNIGHT)
    bot,w=fork.decision()
    mover=bot.choose(w)
    if w.seat!=p or mover.kind!="robber" or mover not in w.actions:
        raise ValueError("Invalid robber preview")
    tile,victim=mover.args
    rows,totals=production(v)
    delta=[new-old for new,old in zip(rows[tile],rows[v.robber],strict=True)]
    def severity(j,t):
        loss=rows[t][j]
        if not loss:
            return 0.
        r=v.board.resources[t]
        rate=bank_rate(v.board.ports,v.buildings,j,r)
        return loss/max(1,totals[j][r])*rate/4
    others=[j for j in range(4) if j!=p]
    threat=lambda j: max(0,v.scores[j]-4)/6
    scarce=[severity(j,tile)-severity(j,v.robber) for j in range(4)]
    x=[float(a==KNIGHT),v.scores[p]/10,max(v.scores)/10,sum(v.hand)/12,
       float(victim is not None),knights[p]/6,max(knights[j] for j in others)/6,
       delta[p]/8,sum(delta[j] for j in others)/16]
    z=[scarce[p],sum(scarce[j] for j in others),sum(threat(j)*scarce[j] for j in others),
       max(threat(j)*scarce[j] for j in others),
       float(victim is not None and v.scores[victim]==max(v.scores[j] for j in others))]
    alt=END if a==KNIGHT else KNIGHT
    return dict(step=i,turn=v.turn,actions=[[a.kind,[]],[alt.kind,[]]],
                robber_preview=[tile,victim],x=x,extended=x+z)


def census(keys):
    s=core.source(*keys)
    p=None
    for i in range(20000):
        if s.game.winner is not None:
            break
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and not guard and not locked(bot):
            p=capture(s,v,a,i)
            if p:
                break
        s.advance(a)
    else:
        raise ValueError("Unfinished census")
    return {**dict(zip(KEYS,keys,strict=True)),"menus":{"economic":p} if p else {}}


def structural(g,p):
    return sum(b[1] for b in g.buildings if b and b[0]==p)


def branch(sim,a,key,p):
    s=deepcopy(sim,memory(sim))
    g=s.game
    g.dice=dice(key^0x523D59)
    sampled_future(g,key^0x523D3A)
    limit=g.turn+12
    initial=structural(g,p)
    saved=None
    g.validate(a)
    s.advance(a)
    for _ in range(20000):
        if g.winner is not None:
            built=saved if saved is not None else (1 if structural(g,p)>initial else None)
            return [int(g.winner==p),g.turn,built]
        if saved is None and g.turn>=limit:
            saved=int(structural(g,p)>initial)
        bot,v=s.decision()
        s.advance(bot.choose(v))
    raise ValueError("Unfinished rollout")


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
    if v.seat!=r["seat"] or before or locked(bot) or capture(s,v,a,i)!=p:
        raise ValueError("Wrong natural prefix")
    opts=[Action(k,tuple(z)) for k,z in p["actions"]]
    k=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(k*16,k*16+n))
    outcomes=[[branch(s,m,x,r["seat"]) for m in opts] for x in tapes]
    return dict(r,position=dict(p,tapes=tapes,rollouts=outcomes))


def fit_heads(data):
    ext=[{"position":dict(r["position"],x=r["position"]["extended"])} for r in data]
    return dict(base=fit(data),scarcity=fit(ext))


def metrics(data,heads):
    result={}
    for strict in (False,True):
        p=[r["position"] for r in data if r["strict"]==strict]
        base=[predict(heads["base"],x["x"]) for x in p]
        use={i for i,x in enumerate(p) if predict(heads["scarcity"],x["extended"])>=MARGIN}
        matched=set(sorted(range(len(p)),key=lambda i:(-base[i],i))[:len(use)])
        c=Counter()
        for i,x in enumerate(p):
            pick=dict(anchor=False,always=True,base=base[i]>=MARGIN,scarcity=i in use,matched=i in matched)
            c["menus"]+=1
            for k,b in pick.items():
                c[k+"_edits"]+=int(b)
            for j,y in enumerate(x["rollouts"]):
                c["pairs"]+=1
                known=all(z[2] is not None for z in y)
                c["structural_pairs"]+=int(known)
                for k,b in pick.items():
                    c[k]+=y[int(b)][0]
                    if known:
                        c[k+"_built"]+=y[int(b)][2]
                c["scarcity_"+("first" if j<len(x["rollouts"])//2 else "second")]+=y[int(pick["scarcity"])][0]-y[0][0]
        result[str(int(strict))]=dict(c)
    return result


def gate(m):
    return all(c["scarcity_edits"]>=4 and c["scarcity"]>=max(c[k] for k in ("anchor","always","base","matched"))+2
               and min(c["scarcity_first"],c["scarcity_second"])>=0 for c in m.values())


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
            print(k,out["coverage"][k],len(chosen),flush=True)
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
