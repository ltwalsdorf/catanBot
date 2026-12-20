"""Fit robber tile alternatives that change bank rationing, keeping the victim fixed."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output

from board import TILES
from simulator import Action
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_cross_architecture_proposals as ref
import train_graph_proposal_strata as framework

SEED=47247000
BOARDS=96
BUCKETS=("ration",)
QUOTA={"fit":12,"hold":10}
TAPES={"fit":6,"hold":8}
core=ref.core


def pay_claims(claims,available):
    if sum(claims)<=available:
        return list(claims)
    if sum(x>0 for x in claims)==1:
        return [min(x,available) for x in claims]
    return [0]*len(claims)


def payout(v,tile):
    """Expected gross claims and actual payments in pips, fixing public bank stock."""
    ledger=[[[0]*4 for _ in range(5)] for _ in range(13)]
    for t,corners in enumerate(TILES):
        n,r=v.board.numbers[t],v.board.resources[t]
        if t!=tile and n:
            for q in corners:
                b=v.buildings[q]
                if b is not None:
                    ledger[n][r][b[0]]+=b[1]
    gross,net=[0]*4,[0]*4
    for n in range(2,13):
        w=6-abs(n-7)
        for r,claims in enumerate(ledger[n]):
            for j,amount in enumerate(pay_claims(claims,v.bank[r])):
                gross[j]+=w*claims[j]
                net[j]+=w*amount
    return gross,net


def capture(bot,v,a,step):
    p=v.seat
    if (v.phase!="robber" or a.kind!="robber" or a not in v.actions or a.args[1] is None
            or max(v.scores)>=9 or not 3<=v.scores[p]<=8 or min(v.bank)>4):
        return {}
    rivals=[j for j in range(4) if j!=p]
    lead=max(v.scores[j] for j in rivals)
    # The small priority for leaders is declared before observing outcomes.
    weights=[0 if j==p else 3 if v.scores[j]==lead else 1 for j in range(4)]
    values={b:bot.score(v,b) for b in v.actions if b.kind=="robber" and b.args[1]==a.args[1]}
    if len(values)<3 or max(values.values())>=100:
        return {}
    legal=[b for b,s in values.items() if b!=a and s>=values[a]-9]
    if len(legal)<2:
        return {}
    def tie(b):
        return values[b],b.args
    top=max(legal,key=tie)
    flows={b:payout(v,b.args[0]) for b in [a,*legal]}
    def merit(e):
        return 5*e[p]-sum(x*y for x,y in zip(e,weights,strict=True))
    def r_gain(b,root):
        bg,bn=flows[b];rg,rn=flows[root]
        return merit(bn)-merit(rn)-(merit(bg)-merit(rg))
    feasible=[b for b in legal if b!=top and all(
             merit(flows[b][1])>=merit(flows[r][1])+6 and r_gain(b,r)>=6
             and flows[b][1][p]>=flows[r][1][p]-3 for r in (a,top))]
    if not feasible:
        return {}
    b=max(feasible,key=lambda m:(merit(flows[m][1]),tie(m)))
    ag,an=flows[a]
    common=[v.turn/100,v.scores[p]/10,lead/10,min(v.bank)/19,sum(v.hand)/12,v.hand_sizes[a.args[1]]/12]
    def features(m):
        g,n=flows[m]
        return [*common,*((x-y)/36 for x,y in zip(g,ag,strict=True)),
                *((x-y)/36 for x,y in zip(n,an,strict=True)),(values[m]-values[a])/10]
    return {"ration":dict(step=step,turn=v.turn,actions=[core.packed(m) for m in (a,top,b)],
              x=[features(top),features(b)],gross=[flows[m][0] for m in (a,top,b)],
              net=[flows[m][1] for m in (a,top,b)],weights=weights,seat=p,
              ration_uplift=[r_gain(b,r) for r in (a,top)])}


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
        raise ValueError("Failed exact robber bank ration replay")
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
        return {k.replace("graph","ration"):v for k,v in c.items()}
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
