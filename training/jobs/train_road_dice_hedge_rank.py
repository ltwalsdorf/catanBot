"""Nominate roads whose reachable sites hedge an existing production portfolio."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from math import log1p

from board import TOUCHES, TILES
from simulator import Action, longest_road
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_cross_architecture_proposals as ref
import train_graph_proposal_strata as framework

SEED=47047000
BOARDS=108
BUCKETS=("hedge",)
QUOTA={"fit":12,"hold":10}
TAPES={"fit":6,"hold":8}
core=ref.core
NUMBERS=(2,3,4,5,6,8,9,10,11,12)


def incremental(ledger, additions, omit=0):
    """Utility gains are concave within a resource; omit an exact dice total."""
    prior=[sum(ledger[n][r] for n in NUMBERS if n!=omit) for r in range(5)]
    extra=[sum(additions[n][r] for n in NUMBERS if n!=omit) for r in range(5)]
    return sum(log1p((a+b)/5)-log1p(a/5) for a,b in zip(prior,extra,strict=True))


def allot(v,tiles):
    out={d:[0]*5 for d in NUMBERS}
    for t,c in tiles:
        d,r=v.board.numbers[t],v.board.resources[t]
        if d in out and t!=v.robber:
            out[d][r]+=c*(6-abs(7-d))
    return out


def capture(bot,v,a,step):
    p=v.seat
    if (v.phase!="main" or v.offer is not None or max(v.scores)>=9 or not 3<=v.scores[p]<=7
            or a not in v.actions or a.kind not in ("road","bank","buy","end")
            or any(z.kind in ("settlement","city") for z in v.actions)):
        return {}
    values={b:bot.score(v,b) for b in v.actions if b.kind in core.KINDS}
    if max(values.values())>=100:
        return {}
    legal=[b for b,z in values.items() if b!=a and z>=values[a]-10]
    roads=[b for b in legal if b.kind=="road"]
    if len(legal)<2 or not roads:
        return {}
    top=max(legal,key=lambda b:(values[b],b.kind,b.args))
    root=core.initial(v)
    base=core.signature(v,a,root)
    sig={b:core.signature(v,b,root) for b in set(roads+[top])}
    if base[0]>=10 or sig[top][0]>=10:
        return {}
    old=set(core.access(root.buildings,root.roads,p))
    ledger=allot(v,((t,b[1]) for t,corners in enumerate(TILES) for i in corners
                    if (b:=root.buildings[i]) is not None and b[0]==p))
    frontier={}
    all_actions=set(roads+[top,a])
    for act in all_actions:
        node=root if act.kind=="end" else core.pay(v,root,act)
        # Do not nominate a road that changes or contests an award.
        if (act.kind=="road" and (longest_road(node.buildings,node.roads,p)>=5
                or (act!=a and sig[act][0]!=base[0]))):
            if act==a or act==top:
                return {}
            continue
        sites=set(core.access(node.buildings,node.roads,p))-old
        frontier[act]=sites
    candidates=[b for b in roads if b!=top and frontier.get(b)]
    if not candidates:
        return {}
    profiles={}
    for site in set().union(*frontier.values()):
        inc=allot(v,((t,1) for t in TOUCHES[site]))
        pip=sum(map(sum,inc.values()))
        merit=incremental(ledger,inc)
        # Stress a single productive dice total across BOTH current and new sites.
        worst=min([merit,*(incremental(ledger,inc,d) for d in NUMBERS if any(inc[d]))])
        profiles[site]=(round(worst,9),round(merit,9),pip)
    def best(b):
        return max((profiles[i] for i in frontier[b]),default=(0.,0.,0))
    basef,topf=best(a),best(top)
    b=max(candidates,key=lambda t:(best(t),values[t],t.args))
    bf=best(b)
    if bf[0]<=max(basef[0],topf[0])+.04 or bf[2]+2<max(basef[2],topf[2]):
        return {}
    h=[v.turn/100,v.scores[p]/10,max(s for j,s in enumerate(v.scores) if j!=p)/10,
       base[1],sum(v.hand)/12]
    def features(m,f):
        return [*h,*(x-y for x,y in zip(sig[m],base,strict=True)),
                *(int(m.kind==k)-int(a.kind==k) for k in core.KINDS),
                (values[m]-values[a])/10,f[0]-basef[0],f[1]-basef[1],(f[2]-basef[2])/12]
    return {"hedge":dict(step=step,turn=v.turn,actions=[core.packed(m) for m in (a,top,b)],
                    x=[features(top,topf),features(b,bf)],front=[list(t) for t in (basef,topf,bf)],
                    sites=[sorted(frontier[m]) for m in (a,top,b)])}


def census(keys):
    s=core.source(*keys)
    found={}
    for i in range(20000):
        if s.game.winner is not None or len(found)==len(BUCKETS):
            return {**dict(zip(ref.KEYS,keys,strict=True)),"menus":found}
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and not guard and not locked(bot):
            for k,p in capture(bot,v,a,i).items():
                found.setdefault(k,p)
        s.advance(a)
    raise ValueError("Unfinished source")


def label(job):
    r,n=job
    s=core.source(*(r[k] for k in ref.KEYS))
    p=r["position"]
    for i in range(p["step"]+1):
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if i!=p["step"]:
            s.advance(a)
    if v.seat!=r["seat"] or guard or locked(bot) or capture(bot,v,a,i).get(r["bucket"])!=p:
        raise ValueError("Failed exact road hedge replay")
    options=[Action(k,tuple(args)) for k,args in p["actions"]]
    key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(key*16,key*16+n))
    outcomes=[[branch(s,m,t,r["seat"]) for m in options] for t in tapes]
    return {**r,"position":{**p,"tapes":tapes,"rollouts":outcomes}}


def setup():
    init,pins=framework.setup()
    pins["framework"]=pins.pop("job")
    pins["job"]=sha256(Path(__file__).read_bytes()).hexdigest()
    return init,pins


def configure():
    framework.SEED=SEED
    framework.BOARDS=BOARDS
    framework.BUCKETS=BUCKETS
    framework.QUOTA=QUOTA


def renamed(m):
    def cell(c):
        # Shared control metrics use historic Graph names; this arm has no Graph adviser.
        return {k.replace("graph","hedge"):v for k,v in c.items()}
    return {k:dict(total=cell(x["total"]),cells={b:cell(c) for b,c in x["cells"].items()})
            for k,x in m.items()}


def main():
    configure()
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    path=a.output
    path.parent.mkdir(parents=True,exist_ok=True)
    init,pins=setup()
    out=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
             boards=BOARDS,seed=SEED,quota=QUOTA,tapes=TAPES,files={},coverage={},pins=pins,gate=False)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,initargs=init) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(census,framework.jobs(fold),chunksize=2))
            out["files"][fold+"_census"]=core.write_raw(path.with_suffix(f".{fold}-census.json.gz"),rows)
            out["coverage"][fold]=framework.coverage(rows)
            selection=framework.select(rows,fold)
            print(fold,out["coverage"][fold],"selected",len(selection),flush=True)
            if not selection:
                out["decision"]=f"{fold}: insufficient independent opportunities"
                break
            data=list(pool.map(label,((r,TAPES[fold]) for r in selection),chunksize=1))
            out["files"][fold+"_labels"]=core.write_raw(path.with_suffix(f".{fold}-labels.json.gz"),data)
            if fold=="fit":
                model=ref.fit_heads(data)
                p=path.with_suffix(".model.json")
                save(p,model)
                out["files"]["model"]=sha256(p.read_bytes()).hexdigest()
            m=framework.metrics(data,model)
            out[fold]=renamed(m)
            print(fold,out[fold],flush=True)
            if fold=="hold":
                out["gate"]=framework.gate(m)
                out["decision"]="Queue 1,008-game prospective comparison" if out["gate"] else "No advancement from paired diagnostic"
    save(path,out)


if __name__=="__main__":
    main()
