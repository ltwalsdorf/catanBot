"""Compare terminal-only and rival-conversion-augmented legal move rankers."""
import argparse
from collections import Counter
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from simulator import Action, COSTS, longest_road
from planning_certified_finish import advance,score,certificate
from planning_v2 import production
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_recent_pooled_economic_rank import memory,dice,sampled_future
import train_graph_proposal_strata as fw

core=fw.ref.core
KEYS=fw.KEYS
SEED=49847000
BOARDS=60
QUOTA={"fit":14,"hold":12}
TAPES={"fit":8,"hold":8}
MARGIN=.04


KINDS=("road","bank","buy","city","settlement","end")
AUX_WEIGHT=.25


def capture(bot,v,a,i):
    p=v.seat
    rivals=[(p+i)%4 for i in (1,2,3)]
    peak=max(v.scores[j] for j in rivals)
    if (a.kind not in KINDS or v.offer is not None or v.phase!="main"
        or not 5<=v.scores[p]<=9 or peak<7 or a not in v.actions):
        return None
    opts=[m for m in v.actions if m.kind in KINDS and m.kind!=a.kind]
    qa=bot.score(v,a)
    if not opts or qa>=100 or certificate(v):
        return None
    qb,b=max(((bot.score(v,m),m) for m in opts),
             key=lambda q:(q[0],q[1].kind,q[1].args))
    if qb>=100:
        return None
    st=core.initial(v)
    def delta(m):
        if m.kind=="buy":
            return 0,-sum(COSTS["buy"])
        after=st if m.kind=="end" else advance(st,p,v.board,m)
        return score(after,p)-score(st,p), sum(after.hand)-sum(st.hand)
    da,db=delta(a),delta(b)
    if v.scores[p]+max(da[0],db[0])>=10 or (v.scores[p]==9 and "buy" in (a.kind,b.kind)):
        return None
    rates=production(v.board,v.buildings,v.robber)
    x=[v.turn/100,v.scores[p]/10,peak/10,sum(v.hand)/12,(qb-qa)/10,
       (db[0]-da[0])/2,(db[1]-da[1])/5,
       *(int(b.kind==k)-int(a.kind==k) for k in KINDS)]
    leaders=[j for j in rivals if v.scores[j]==peak]
    for j in rivals:
        x+= [v.scores[j]/10,v.hand_sizes[j]/10,v.development_sizes[j]/4,
             sum(rates[j]),longest_road(v.buildings,v.roads,j)/10,v.knights_played[j]/4]
    return dict(step=i,turn=v.turn,actions=[[m.kind,list(m.args)] for m in (a,b)],
                leaders=leaders,peak=peak,x=x)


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
            p=capture(bot,v,a,i)
            if p:
                break
        s.advance(a)
    else:
        raise ValueError("Unfinished census")
    return {**dict(zip(KEYS,keys,strict=True)),"menus":{"economic":p} if p else {}}


def conversion(g, leaders, peak):
    return int(g.winner in leaders or any(g.score(j)>peak for j in leaders))


def branch(sim,a,key,p,leaders,peak):
    s=deepcopy(sim,memory(sim))
    g=s.game
    g.dice=dice(key^0xC4D621)
    sampled_future(g,key^0xC4D6C5)
    limit=g.turn+4
    saved=None
    g.validate(a)
    s.advance(a)
    for _ in range(20000):
        if saved is None:
            if conversion(g,leaders,peak):
                saved=1
            elif g.turn>=limit or g.winner is not None:
                saved=0
        if g.winner is not None:
            return [int(g.winner==p),g.turn,saved]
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
    if v.seat!=r["seat"] or before or locked(bot) or capture(bot,v,a,i)!=p:
        raise ValueError("Wrong natural prefix")
    opts=[Action(k,tuple(z)) for k,z in p["actions"]]
    k=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(k*16,k*16+n))
    outcomes=[[branch(s,m,x,r["seat"],p["leaders"],p["peak"]) for m in opts] for x in tapes]
    return dict(r,position=dict(p,tapes=tapes,rollouts=outcomes))


def fit_heads(data):
    ext=[{"position":dict(r["position"],rollouts=[
        [[w-AUX_WEIGHT*event,turn,event] for w,turn,event in pair]
        for pair in r["position"]["rollouts"]])} for r in data]
    return dict(base=fit(data),augmented=fit(ext))


def metrics(data,heads):
    result={}
    for strict in (False,True):
        p=[r["position"] for r in data if r["strict"]==strict]
        base=[predict(heads["base"],x["x"]) for x in p]
        use={i for i,x in enumerate(p) if predict(heads["augmented"],x["x"])>=MARGIN}
        matched=set(sorted(range(len(p)),key=lambda i:(-base[i],i))[:len(use)])
        c=Counter()
        for i,x in enumerate(p):
            c["diff_matched"]+=int((i in use)!=(i in matched))
            pick=dict(anchor=False,always=True,base=base[i]>=MARGIN,augmented=i in use,matched=i in matched)
            c["menus"]+=1
            for k,b in pick.items():
                c[k+"_edits"]+=int(b)
            for j,y in enumerate(x["rollouts"]):
                c["pairs"]+=1
                known=all(z[2] is not None for z in y)
                c["observed_pairs"]+=int(known)
                for k,b in pick.items():
                    c[k]+=y[int(b)][0]
                    if known:
                        c[k+"_rival_conversion"]+=y[int(b)][2]
                c["augmented_"+("first" if j<len(x["rollouts"])//2 else "second")]+=y[int(pick["augmented"])][0]-y[0][0]
        result[str(int(strict))]=dict(c)
    return result


def gate(m):
    return all(c["augmented_edits"]>=4 and c["diff_matched"]>=2 and c["augmented"]>=max(c[k] for k in ("anchor","always","base","matched"))+2
               and min(c["augmented_first"],c["augmented_second"])>=0 for c in m.values())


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
