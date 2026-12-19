"""Census separate wait/spend directions and test previously excluded End alternatives."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import train_coverage_first_rank as core
import train_phase_adapter_rank as prior
from simulator import Action
from train_expert_disagreement import fit, locked, predict
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch

SEED=44347000
BOARDS={"fit":108,"hold":84}
QUOTA={"fit":16,"hold":12}
TAPES={"fit":6,"hold":8}
KEYS=prior.KEYS
BUCKETS=("end:near","end:wide","paid:near","paid:wide")
MARGIN=.04


def bucket(anchor,score_delta):
    return ("end" if anchor=="end" else "paid")+(":near" if score_delta>=-7 else ":wide")


def capture(bot,v,a,i,seen):
    if v.phase!="main" or v.offer is not None or a.kind not in core.KINDS or max(v.scores)>=9:
        return {}
    legal=[b for b in v.actions if b.kind in core.KINDS]
    if not any((b.kind=="end")!=(a.kind=="end") for b in legal):
        return {}
    stage=prior.phase(v.scores,v.seat)
    if all(stage+"/"+k in seen for k in BUCKETS if k.startswith("end" if a.kind=="end" else "paid")):
        return {}
    values={b:bot.score(v,b) for b in legal}
    if max(values.values())>=100:
        return {}
    root=core.initial(v)
    av=core.signature(v,a,root)
    ranked=[]
    for b in legal:
        if (b.kind=="end")== (a.kind=="end"):
            continue
        bv=core.signature(v,b,root)
        if bv!=av and bv[0]<10:
            ranked.append((values[b],b.kind,b.args,b,bv))
    if not ranked or av[0]>=10:
        return {}
    score,_,_,b,bv=max(ranked,key=lambda x:x[:3])
    delta=score-values[a]
    k=stage+"/"+bucket(a.kind,delta)
    if k in seen:
        return {}
    x=[v.turn/100,v.scores[v.seat]/10,max(s for j,s in enumerate(v.scores) if j!=v.seat)/10,
       av[1],sum(v.hand)/12,*[u-w for u,w in zip(bv,av,strict=True)],
       *[int(b.kind==k)-int(a.kind==k) for k in core.KINDS],delta/10]
    return {k:dict(step=i,turn=v.turn,stage=stage,actions=[core.packed(a),core.packed(b)],
                   x=x,opposite_actions=len(ranked),opposite_kinds=len({j[1] for j in ranked}))}


def census(keys):
    s=core.source(*keys)
    found={}
    for i in range(20000):
        if s.game.winner is not None:
            return dict(zip(KEYS,keys,strict=True),menus=found)
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and not guard and not locked(bot):
            found.update(capture(bot,v,a,i,found))
        s.advance(a)
    raise ValueError("Unfinished source")


def coverage(rows):
    report={}
    for strict in (False,True):
        style=[r for r in rows if r["strict"]==strict]
        groups={}
        for k in (*BUCKETS,*(s+"/"+k for s in prior.STAGES for k in BUCKETS)):
            matches=[(r,[p for name,p in r["menus"].items() if name==k or name.split("/")[1]==k])
                     for r in style]
            groups[k]=dict(games=sum(bool(x) for r,x in matches),
                           boards=len({r["seed"] for r,x in matches if x}),
                           three_or_more=len({r["seed"] for r,x in matches
                                              if any(p["opposite_actions"]>=3 for p in x)}))
        report[str(int(strict))]=groups
    return report


def select(rows,fold):
    chosen=[]
    for strict in (False,True):
        pool=[(r,k,p) for r in rows if r["strict"]==strict
              for k,p in r["menus"].items() if k.endswith("/end:wide")]
        used=set()
        balance=Counter()
        for _ in range(QUOTA[fold]):
            available=[(r,k,p) for r,k,p in pool if r["seed"] not in used]
            if not available:
                return []
            r,k,p=min(available,key=lambda q:(
                sum(balance[field,q[0][field]] for field in ("seat","order"))+
                balance["stage",q[2]["stage"]],
                sha256(f'{q[0]["seed"]}/{q[0]["seat"]}/{q[1]}'.encode()).digest()))
            used.add(r["seed"])
            balance.update([("seat",r["seat"]),("order",r["order"]),("stage",p["stage"])])
            chosen.append({**{z:r[z] for z in KEYS},"bucket":k,"position":p})
    return chosen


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
        raise ValueError("Exact End-to-spend fork failed replay")
    k,args=p["actions"][1]
    alt=Action(k,tuple(args))
    mask=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    tapes=list(range(mask*16,mask*16+n))
    outcomes=[[branch(s,m,z,r["seat"]) for m in (a,alt)] for z in tapes]
    return {**r,"position":{**p,"tapes":tapes,"rollouts":outcomes}}


def choose(p,model):
    return int(predict(model,p["x"])>=MARGIN)


def metrics(rows,model):
    out={}
    for strict in (False,True):
        c=Counter()
        for r in rows:
            if r["strict"]!=strict:
                continue
            p=r["position"]
            use=choose(p,model)
            c["menus"]+=1
            c["edits"]+=use
            for i,(a,b) in enumerate(p["rollouts"]):
                c["pairs"]+=1
                c["wait"]+=a[0]
                c["spend"]+=b[0]
                c["learned"]+=(a,b)[use][0]
                c["first" if i<len(p["rollouts"])//2 else "second"]+=use*(b[0]-a[0])
        out[str(int(strict))]=dict(c)
    return out


def passes(held):
    return all(d["edits"]>=6 and d["learned"]>=max(d["wait"],d["spend"])+2
               and min(d["first"],d["second"])>=0 for d in held.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    d=Path("docs")
    cat={r["id"]:r for r in json.loads((d/"bots.json").read_bytes())}
    config,graph=[(d/cat[k]["path"]).read_bytes() for k in (core.CONTROL,"graph-imitation")]
    if sha256(config).hexdigest()!=core.PIN:
        raise ValueError("Wrong incumbent")
    report=dict(seed=SEED,boards=BOARDS,quotas=QUOTA,tapes=TAPES,files={},coverage={},gate=False,
                base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
                pins={k:sha256(b).hexdigest() for k,b in dict(champion=config,graph=graph,
                    simulator=Path("simulator.py").read_bytes(),job=Path(__file__).read_bytes()).items()})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(a.workers,initializer=core.core.init,
                             initargs=(str(d/"runtime"),json.loads(config),graph)) as pool:
        for fold,off in (("fit",0),("hold",2000)):
            jobs=[(SEED+off+i,i%6,p,b) for i in range(BOARDS[fold]) for p in range(4) for b in (False,True)]
            rows=list(pool.map(census,jobs,chunksize=2))
            report["files"][fold+"_census"]=core.write_raw(a.output.with_suffix(f".{fold}-census.json.gz"),rows)
            report["coverage"][fold]=coverage(rows)
            chosen=select(rows,fold)
            print(fold,{b:{k:v[k] for k in BUCKETS} for b,v in report["coverage"][fold].items()},
                  "selected",len(chosen),flush=True)
            if not chosen:
                report["decision"]=f"{fold}: too few independent End-to-wide-spend boards"
                break
            labels=list(pool.map(label,((r,TAPES[fold]) for r in chosen),chunksize=1))
            report["files"][fold+"_labels"]=core.write_raw(a.output.with_suffix(f".{fold}-labels.json.gz"),labels)
            if fold=="fit":
                model=fit(labels)
                path=a.output.with_suffix(".model.json")
                save(path,model)
                report["files"]["model"]=sha256(path.read_bytes()).hexdigest()
            report[fold]=metrics(labels,model)
            print(fold,report[fold],flush=True)
            if fold=="hold":
                report["gate"]=passes(report[fold])
                report["decision"]="Advance to prospective full-game test" if report["gate"] else "Wide End alternatives did not clear paired gate"
    save(a.output,report)


if __name__=="__main__":
    main()
