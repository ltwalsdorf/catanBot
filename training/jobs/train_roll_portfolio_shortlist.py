"""Compare public downside-aware project portfolios with score-based alternatives."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from planning_economy_beam import access
from simulator import COSTS, covers
from planning_certified_finish import initial
from simulator import Action
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_project_menu_rank import pay,rates
from train_recent_pooled_economic_rank import branch
import train_coverage_first_rank as core

SEED=43647000
BOARDS=96
TAPES={"fit":4,"hold":6}
CAP={"fit":28,"hold":24}
MIN_BOARDS=12
KINDS=core.KINDS
ARMS=("anchor","mean","runner","hedge")
KEYS=("seed","order","seat","strict")
MARGIN=.04

GOALS=("city","settlement","buy")


def lower_quartile(distribution):
    remaining=9
    value=0
    for count,n in sorted(distribution):
        take=min(n,remaining)
        value+=count*take
        remaining-=take
        if not remaining:
            return value/9
    raise ValueError("Incomplete payout distribution")


def breadth(v,after,a):
    p=v.seat
    legal=(after.buildings.count((p,2))<4 and (p,1) in after.buildings,
           bool(access(after.buildings,after.roads,p)),
           v.development_remaining>int(a.kind=="buy"))
    dist=[]
    for weight,gain,_ in rates(v,after):
        h=tuple(x+y for x,y in zip(after.hand,gain,strict=True))
        count=sum(bool(ok) and covers(h,COSTS[k]) for k,ok in zip(GOALS,legal,strict=True))
        dist.append((count,weight))
    return sum(c*w for c,w in dist)/36,lower_quartile(dist)


def shortlist(opts):
    """Keep one mean candidate and compare equal-size score and downside menus."""
    if len(opts)<3:
        return None
    mean=max(opts,key=lambda r:(r[3][0],r[0],r[1].kind,r[1].args))
    other=[r for r in opts if r[1]!=mean[1]]
    runner=max(other,key=lambda r:(r[0],r[1].kind,r[1].args))
    hedge=max(other,key=lambda r:(r[3][1],r[0],r[1].kind,r[1].args))
    if hedge[1]==runner[1] or hedge[3][1]<=runner[3][1]:
        return None
    return mean,runner,hedge


def capture(bot,v,a,i,seen):
    p=v.seat
    key="exchange" if a.kind=="end" else "build"
    if (key in seen or v.phase!="main" or v.offer is not None or not 3<=v.scores[p]<=7
        or max(v.scores)>=9 or a.kind not in KINDS or a not in v.actions):
        return {}
    legal=[b for b in v.actions if b.kind in KINDS]
    if len(legal)<4:
        return {}
    values={b:bot.score(v,b) for b in legal}
    if max(values.values())>=100:
        return {}
    root=initial(v)
    after={b:root if b.kind=="end" else pay(v,root,b) for b in legal}
    signatures={b:core.signature(v,b,root) for b in legal}
    base=signatures[a]
    if base[0]>=10:
        return {}
    opts=[(values[b],b,signatures[b],breadth(v,n,b)) for b,n in after.items()
          if b!=a and signatures[b][0]<10]
    q=shortlist(opts)
    if q is None:
        return {}
    ab=breadth(v,after[a],a)
    features=[]
    for value,b,y,portfolio in q:
        features.append([v.turn/100,v.scores[p]/10,max(v.scores)/10,sum(v.hand)/12,
                         (value-values[a])/10,*[int(b.kind==h)-int(a.kind==h) for h in KINDS],
                         *[n-m for m,n in zip(base,y,strict=True)],
                         *[n-m for m,n in zip(ab,portfolio,strict=True)],*ab])
    return {key:dict(step=i,turn=v.turn,legal_count=len(legal),actions=[core.packed(a),
                *(core.packed(b) for _,b,_,_ in q)],scores=[values[a],*(z[0] for z in q)],
                breadth=[list(ab),*[list(z[3]) for z in q]],x=features)}

def census(keys):
    s=core.source(*keys)
    p=keys[2]
    found={}
    for i in range(20000):
        if s.game.winner is not None or len(found)==2:
            return {**dict(zip(KEYS,keys,strict=True)),"menus":found}
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==p and not guard and not locked(bot):
            found.update(capture(bot,v,a,i,found))
        s.advance(a)
    raise ValueError("Source unfinished")


def select(rows,fold):
    plan=[]
    for strict in (False,True):
        used=set()
        for bucket_name in ("exchange","build"):
            pool=[r for r in rows if r["strict"]==strict and bucket_name in r["menus"]]
            seen=set()
            counter=Counter()
            for _ in range(CAP[fold]//2):
                avail=[r for r in pool if r["seed"] not in seen and (r["seed"],r["seat"]) not in used]
                if not avail:
                    return []
                r=min(avail,key=lambda q:(counter["seat",q["seat"]]+counter["order",q["order"]],
                            sha256(f'{bucket_name}/{q["seed"]}/{q["seat"]}'.encode()).digest()))
                seen.add(r["seed"])
                used.add((r["seed"],r["seat"]))
                counter.update([("seat",r["seat"]),("order",r["order"])])
                plan.append({**{k:r[k] for k in KEYS},"bucket":bucket_name,"position":r["menus"][bucket_name]})
            if len({r["seed"] for r in pool})<MIN_BOARDS:
                return []
    return plan


def label(job):
    r,n=job
    s=core.source(*(r[k] for k in KEYS))
    p=r["position"]
    for i in range(p["step"]+1):
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if i!=p["step"]:
            s.advance(a)
    if v.seat!=r["seat"] or guard or locked(bot) or capture(bot,v,a,i,{}).get(r["bucket"])!=p:
        raise ValueError("Legal shortlist failed exact replay")
    options=[Action(k,tuple(args)) for k,args in p["actions"]]
    key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(key*16,key*16+n))
    outcomes=[[branch(s,m,t,r["seat"]) for m in options] for t in tapes]
    return {**r,"position":{**p,"tapes":tapes,"rollouts":outcomes}}


def fit_heads(rows):
    # Train the same ranker and use the same per-candidate label budget for both two-slot menus.
    return {name:fit([{"position":dict(x=r["position"]["x"][j-1],
                       rollouts=[[z[0],z[j]] for z in r["position"]["rollouts"]])}
                       for r in rows for j in indices])
            for name,indices in (("score",(1,2)),("downside",(1,3)))}


def choose(p,model,indices):
    value,j=max((predict(model,p["x"][k-1]),-k) for k in indices)
    return -j if value>=MARGIN else 0


def metrics(rows,model):
    out={}
    for strict in (False,True):
        c=Counter()
        for r in rows:
            if r["strict"]!=strict:
                continue
            p=r["position"]
            score_pick=choose(p,model["score"],(1,2))
            div_pick=choose(p,model["downside"],(1,3))
            c["positions"]+=1
            c["pairs"]+=len(p["rollouts"])
            c["different"]+=score_pick!=div_pick
            c["uses_hedge_slot"]+=div_pick==3
            for j,k in enumerate(ARMS):
                c[k]+=sum(z[j][0] for z in p["rollouts"])
            for j,k in ((score_pick,"score"),(div_pick,"downside")):
                c[k+"_edits"]+=j!=0
                for i,z in enumerate(p["rollouts"]):
                    c[k]+=z[j][0]
                    c[k+("_first" if i<len(p["rollouts"])//2 else "_second")]+=z[j][0]-z[0][0]
        out[str(int(strict))]=dict(c)
    return out


def coverage(rows):
    return {str(int(s)):{k:dict(games=sum(k in r["menus"] for r in rows if r["strict"]==s),
        boards=len({r["seed"] for r in rows if r["strict"]==s and k in r["menus"]}))
        for k in ("exchange","build")} for s in (False,True)}


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    d=Path("docs")
    cat={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    control,graph=[(d/cat[k]["path"]).read_bytes() for k in (core.CONTROL,"graph-imitation")]
    if sha256(control).hexdigest()!=core.PIN:
        raise ValueError("Wrong incumbent")
    report=dict(seed=SEED,boards=BOARDS,tapes=TAPES,cap=CAP,files={},counts={},gate=False,arms=ARMS,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins={k:sha256(b).hexdigest() for k,b in dict(champion=control,graph=graph,
                      simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes()).items()})
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,
                             initargs=(str(d/"runtime"),json.loads(control),graph)) as pool:
        for fold,offset in (("fit",0),("hold",2000)):
            jobs=[(SEED+offset+i,i%6,p,s) for i in range(BOARDS) for p in range(4) for s in (False,True)]
            rows=list(pool.map(census,jobs,chunksize=2))
            report["files"][fold+"_census"]=core.write_raw(a.output.with_suffix(f".{fold}-census.json.gz"),rows)
            report["counts"][fold]=coverage(rows)
            picked=select(rows,fold)
            print(fold,report["counts"][fold],"selected",len(picked),flush=True)
            if not picked:
                report["decision"]=f"{fold}: insufficient independent boards for equal quotas"
                break
            labels=list(pool.map(label,((r,TAPES[fold]) for r in picked),chunksize=1))
            report["files"][fold+"_labels"]=core.write_raw(a.output.with_suffix(f".{fold}-labels.json.gz"),labels)
            if fold=="fit":
                model=fit_heads(labels)
                modelpath=a.output.with_suffix(".model.json")
                save(modelpath,model)
                report["files"]["model"]=sha256(modelpath.read_bytes()).hexdigest()
            report[fold]=metrics(labels,model)
            print(fold,report[fold],flush=True)
            if fold=="hold":
                report["gate"]=all(r["uses_hedge_slot"]>=6 and r["different"]>=6 and
                                   r["downside"]>=max(r[k] for k in (*ARMS,"score"))+2 and
                                   min(r["downside_first"],r["downside_second"])>=0
                                   for r in report[fold].values())
                report["decision"]="Advance to full-game screen" if report["gate"] else "Downside shortlist did not clear paired gate"
    save(a.output,report)


if __name__=="__main__":
    main()
