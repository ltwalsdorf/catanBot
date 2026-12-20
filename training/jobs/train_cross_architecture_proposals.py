"""Compare cross-architecture legal move proposals against score alternatives."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from simulator import Action
from train_expert_disagreement import fit,locked,predict
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_coverage_first_rank as core
import validate_strong as standard

SEED=45447000
BOARDS=72
TAPES={"fit":4,"hold":6}
CAP={"fit":24,"hold":18}
MIN_BOARDS=9
DONORS=("graph","frozen")
ARMS=("anchor","score","donor")
KEYS=("seed","order","seat","strict")
MARGIN=.04


def accept(move,a,top,legal,values):
    return (move in legal and move.kind!=a.kind and move!=top
            and values[move]>=values[a]-10)


def capture(bot,v,a,i,seen,seed):
    p=v.seat
    if (v.phase!="main" or v.offer is not None or not 3<=v.scores[p]<=7 or max(v.scores)>=9
            or a.kind not in core.KINDS or a not in v.actions):
        return {}
    legal=[m for m in v.actions if m.kind in core.KINDS]
    alternatives=[m for m in legal if m.kind!=a.kind]
    if len(alternatives)<2:
        return {}
    values={m:bot.score(v,m) for m in legal}
    if max(values.values())>=100:
        return {}
    root=core.initial(v)
    anchor=core.signature(v,a,root)
    if anchor[0]>=10:
        return {}
    top=max(alternatives,key=lambda m:(values[m],m.kind,m.args))
    if values[top]<values[a]-10:
        return {}
    high=core.signature(v,top,root)
    if high[0]>=10 or high==anchor:
        return {}
    head=[v.turn/100,v.scores[p]/10,max(s for j,s in enumerate(v.scores) if j!=p)/10,
          anchor[1],sum(v.hand)/12]
    out={}
    for donor in DONORS:
        if donor in seen:
            continue
        # Fresh nomination engines deliberately get no earlier private or public observations.
        adviser=standard.bot(donor,seed*20000+i,p)
        alternative=adviser.choose(v)
        if not accept(alternative,a,top,legal,values):
            continue
        after=core.signature(v,alternative,root)
        if after[0]>=10 or after in (anchor,high):
            continue
        x=[]
        for b,z in ((top,high),(alternative,after)):
            x.append([*head,*(u-w for u,w in zip(z,anchor,strict=True)),
                      *(int(b.kind==k)-int(a.kind==k) for k in core.KINDS),(values[b]-values[a])/10])
        out[donor]=dict(step=i,turn=v.turn,actions=[core.packed(m) for m in (a,top,alternative)],x=x)
    return out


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
            found.update(capture(bot,v,a,i,found,keys[0]))
        s.advance(a)
    raise ValueError("Source unfinished")


def select(rows,fold):
    plan=[]
    for strict in (False,True):
        used=set()
        for bucket_name in DONORS:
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
    if v.seat!=r["seat"] or guard or locked(bot) or capture(bot,v,a,i,{},r["seed"]).get(r["bucket"])!=p:
        raise ValueError("Legal shortlist failed exact replay")
    options=[Action(k,tuple(args)) for k,args in p["actions"]]
    key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(key*16,key*16+n))
    outcomes=[[branch(s,m,t,r["seat"]) for m in options] for t in tapes]
    return {**r,"position":{**p,"tapes":tapes,"rollouts":outcomes}}


def fit_heads(rows):
    return {h:fit([{"position":{"x":r["position"]["x"][j-1],
                            "rollouts":[[ab[0],ab[j]] for ab in r["position"]["rollouts"]]}}
                   for r in rows]) for h,j in (("score",1),("donor",2))}


def metrics(rows,model):
    out={}
    for strict in (False,True):
        c=Counter()
        for r in rows:
            if r["strict"]!=strict:
                continue
            p=r["position"]
            moves={h:j if predict(model[h],p["x"][j-1])>=MARGIN else 0
                   for h,j in (("score",1),("donor",2))}
            c["different"]+=moves["score"]!=moves["donor"]
            c["positions"]+=1
            c["pairs"]+=len(p["rollouts"])
            for h,j in moves.items():
                c[h+"_edits"]+=j!=0
            for i,z in enumerate(p["rollouts"]):
                for j,k in enumerate(ARMS):
                    c["fixed_"+k]+=z[j][0]
                for h,j in moves.items():
                    c[h]+=z[j][0]
                    c[h+("_first" if i<len(p["rollouts"])//2 else "_second")]+=z[j][0]-z[0][0]
        out[str(int(strict))]=dict(c)
    return out


def clears(result):
    return all(r["different"]>=4 and r["donor_edits"]>=4 and
               r["donor"]>=max(r[k] for k in ("score","fixed_anchor","fixed_donor","fixed_score"))+2
               and min(r["donor_first"],r["donor_second"])>=0 for r in result.values())


def coverage(rows):
    return {str(int(s)):{k:dict(games=sum(k in r["menus"] for r in rows if r["strict"]==s),
        boards=len({r["seed"] for r in rows if r["strict"]==s and k in r["menus"]}))
        for k in DONORS} for s in (False,True)}


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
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
                report["gate"]=clears(report[fold])
                report["decision"]="Queue 1008-game prospective comparison" if report["gate"] else "External-policy proposals did not clear paired diagnostic"
    save(a.output,report)


if __name__=="__main__":
    main()
