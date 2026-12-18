"""Learn buy-vs-spend decisions from paired terminal wins and actual rival finish windows."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from collect_future_world_teacher import sampled_future
from collect_public_afterstate_menus import stable,state,STATE,family
from collect_search_teacher import init
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from planning_certified_finish import initial,score
from simulator import Action
from train_coverage_first_rank import source,write_raw
from train_distinct_turn_plans import memory
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_project_menu_rank import pay

OTHER=("bank","end","point","road")
FEATURES=("prior_buy_gap","buy_anchor","turn","own_score","max_rival","next_rival","next_rival_cards","rival_cards",
          "development_remaining",*(f"alt_{k}" for k in OTHER),*(f"delta_{k}" for k in STATE))
TAPES=4
RIDGE=.35
MARGIN=.035
CAP={"fit":10,"hold":8}


def capture(bot,v,a,step):
    p=v.seat
    rival=max(x for i,x in enumerate(v.scores) if i!=p)
    if (v.phase!="main" or v.offer is not None or not 5<=v.scores[p]<=9
        or rival<7 or family(a.kind) not in (*OTHER,"buy")):
        return {}
    all_buy=[b for b in v.actions if b.kind=="buy"]
    if len(all_buy)!=1 or bot.score(v,a)>=100:
        return {}
    buy=all_buy[0]
    root=initial(v)
    qb=pay(v,root,buy)
    bs=bot.score(v,buy)
    if bs>=100:
        return {}
    near=(p+1)%4
    out={}
    for kind in (OTHER if a.kind=="buy" else (family(a.kind),)):
        opts=([b for b in v.actions if family(b.kind)==kind] if a.kind=="buy" else [a])
        if not opts:
            continue
        other=max(opts,key=lambda b:(bot.score(v,b),b.kind,b.args))
        os=bot.score(v,other)
        qo=root if other.kind=="end" else pay(v,root,other)
        if os>=100 or max(score(qb,p),score(qo,p))>=10:
            continue
        state_b=state(v,qb,True)
        state_o=state(v,qo)
        features=[(bs-os)/10,int(a==buy),v.turn/100,v.scores[p]/10,rival/10,v.scores[near]/10,
                  v.hand_sizes[near]/8,sum(n for i,n in enumerate(v.hand_sizes) if i!=p)/24,
                  v.development_remaining/25,*(int(kind==k) for k in OTHER),
                  *(x-y for x,y in zip(state_b,state_o,strict=True))]
        out[kind]=dict(step=step,turn=v.turn,group=kind,buy=[buy.kind,list(buy.args)],
                       other=[other.kind,list(other.args)],anchor=int(a==buy),x=features)
    return out


def census(job):
    sim=source(*job)
    slots={}
    for i in range(20000):
        if sim.game.winner is not None:
            return dict(job=job,slots=slots)
        b,v=sim.decision()
        g=locked(b)
        a=b.choose(v)
        if v.seat==job[2] and not g and not locked(b):
            for k,m in capture(b,v,a,i).items():
                token=stable(job,k,i)
                if k not in slots or token<slots[k]["token"]:
                    slots[k]=dict(step=i,token=token,digest=stable(m))
        sim.advance(a)
    raise RuntimeError("Unfinished source")


def plan(rows,limit):
    groups={}
    used=set()
    for strict in (False,True):
        pools={k:[r for r in rows if r["job"][3]==strict and k in r["slots"]] for k in OTHER}
        for _ in range(limit):
            for k in sorted(OTHER,key=lambda k:(len(pools[k]),k)):
                key=f"{strict}:{k}"
                chosen=groups.setdefault(key,[])
                pool=[r for r in pools[k] if tuple(r["job"]) not in used]
                if not pool:
                    continue
                r=min(pool,key=lambda r:(sum(r["job"][0]==z["job"][0] for z in chosen),
                                          sum(r["job"][2]==z["job"][2] for z in chosen),r["slots"][k]["token"]))
                chosen.append(dict(job=r["job"],group=k,**r["slots"][k]))
                used.add(tuple(r["job"]))
    return groups


def replay(r):
    sim=source(*r["job"])
    for i in range(r["step"]+1):
        b,v=sim.decision()
        g=locked(b)
        a=b.choose(v)
        if i<r["step"]:
            sim.advance(a)
    m=capture(b,v,a,i).get(r["group"])
    if v.seat!=r["job"][2] or g or locked(b) or m is None or stable(m)!=r["digest"]:
        raise ValueError("Frozen move pair did not replay")
    return sim,m


def branch(sim,memo,action,key,seat,start_turn):
    s=deepcopy(sim,dict(memo))
    s.game.dice=dice(key ^ 0x83157AF91)
    sampled_future(s.game,key ^ 0x6B2A8801F)
    s.game.validate(action)
    s.advance(action)
    reached=False
    for _ in range(20000):
        if s.game.winner is not None:
            win=int(s.game.winner==seat)
            state="next_focal_turn" if reached else ("focal_finish" if win else "rival_finish")
            return dict(win=win,early=state,turn=s.game.turn)
        b,v=s.decision()
        if v.seat==seat and v.turn>start_turn and v.phase=="roll":
            reached=True
        s.advance(b.choose(v))
    raise RuntimeError("Unfinished rollout")


def label(row):
    sim,m=replay(row)
    memo=memory(sim)
    keys=[int(stable("purchase-competing-risk-v1",row["job"],row["step"],i)[:15],16) for i in range(TAPES)]
    acts=[Action(k,tuple(v)) for k,v in (m["other"],m["buy"])]
    return dict(row=row,menu=m,keys=keys,outcomes=[
        [branch(sim,memo,b,key,row["job"][2],m["turn"]) for b in acts] for key in keys])


def value(o,penalty):
    return o["win"]-penalty*(o["early"]=="rival_finish")


def fit(rows,penalty):
    x=np.array([r["menu"]["x"] for r in rows])
    y=np.array([[value(b,penalty)-value(o,penalty) for o,b in r["outcomes"]]
                for r in rows]).mean(axis=1)
    support=Counter((r["row"]["job"][3],r["row"]["group"]) for r in rows)
    w=np.array([1/support[(r["row"]["job"][3],r["row"]["group"])] for r in rows])
    w=w/w.sum()
    scale=np.maximum(.08,np.sqrt(np.average(x*x,axis=0,weights=w)))
    z=x/scale
    beta=np.linalg.solve((z*w[:,None]).T@z+RIDGE*np.eye(z.shape[1]),z.T@(w*y))
    return dict(penalty=penalty,scale=scale.tolist(),beta=beta.tolist())


def select(m,model):
    a=m["anchor"]
    delta=(np.array(m["x"])/model["scale"])@np.array(model["beta"])
    return 1-a if (1-2*a)*delta>=MARGIN else a


def metrics(rows,models):
    groups={}
    split={}
    boards={}
    for z in rows:
        m=z["menu"]
        strict=str(z["row"]["job"][3]).lower()
        sk=strict+":"+m["group"]
        n=split.setdefault(sk,Counter())
        n["positions"]+=1
        boards.setdefault(sk,set()).add(z["row"]["job"][0])
        g=groups.setdefault(strict,{k:Counter() for k in ("incumbent",*models)})
        picks={k:select(m,v) for k,v in models.items()}
        for o,b in z["outcomes"]:
            n["buy_only_win"]+=b["win"]>o["win"]
            n["other_only_win"]+=o["win"]>b["win"]
            n["tapes"]+=1
            for k,d in (("other",o),("buy",b)):
                n[k+":"+d["early"]]+=1
        for k,i in dict(incumbent=m["anchor"],**picks).items():
            g[k]["edits"]+=i!=m["anchor"]
            for p in z["outcomes"]:
                g[k]["n"]+=1
                g[k]["win"]+=p[i]["win"]
                g[k][p[i]["early"]]+=1
    return dict(regimes={k:{n:dict(z) for n,z in g.items()} for k,g in groups.items()},
                alternatives={k:dict(v,boards=len(boards[k])) for k,v in split.items()})


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=35347000)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    docs=Path("docs")
    cat={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champ=(docs/cat[CONTROL]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:
        raise ValueError("Wrong incumbent")
    pools={k:[(a.seed+o+i,i%6,s,t) for i in range(36) for s in range(4) for t in (False,True)]
           for k,o in (("fit",0),("hold",2000))}
    meta=dict(seed=a.seed,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),champion=PIN,
              graph=sha256(graph).hexdigest(),source=sha256(Path(__file__).read_bytes()).hexdigest(),
              simulator=sha256(Path("simulator.py").read_bytes()).hexdigest(),features=FEATURES,tapes=TAPES,
              ridge=RIDGE,margin=MARGIN,plan=stable(pools))
    models={}
    hashes={}
    menus={}
    plans={}
    labeled={}
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for k,jobs in pools.items():
            menus[k]=[]
            for i,r in enumerate(pool.map(census,jobs,chunksize=2),1):
                menus[k].append(r)
                if i%48==0:
                    print(k,"census",i,len(jobs),flush=True)
            plans[k]=plan(menus[k],CAP[k])
        for k,v in (("census",menus),("plan",plans)):
            hashes[k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),v)
        counts={k:{s:len(v) for s,v in g.items()} for k,g in plans.items()}
        supported=all(n>=5 for g in counts.values() for n in g.values())
        print("plan",counts,supported,flush=True)
        if supported:
            for k in ("fit","hold"):
                rows=[r for group in plans[k].values() for r in group]
                labeled[k]=[]
                for i,z in enumerate(pool.map(label,rows),1):
                    labeled[k].append(z)
                    if i%16==0:
                        print(k,"labels",i,len(rows),flush=True)
                hashes[k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),labeled[k])
                if k=="fit":
                    models={n:fit(labeled[k],p) for n,p in (("terminal",0.),("race",.30))}
                    path=a.output.with_suffix(".model.json")
                    save(path,models)
                    hashes["model"]=sha256(path.read_bytes()).hexdigest()
                    print("model frozen",hashes["model"],flush=True)
    held=metrics(labeled.get("hold",[]),models)
    advance=supported and all(g["race"]["edits"]>=5 and g["race"]["win"]>max(g["terminal"]["win"],g["incumbent"]["win"])
                              for g in held["regimes"].values())
    q=dict(meta=meta,hashes=hashes,counts=counts,supported=supported,held=held,
           branches=TAPES*2*sum(len(v) for v in labeled.values()),diagnostic_pass=advance)
    save(a.output,q)
    print(json.dumps(q),flush=True)


if __name__=="__main__":
    main()
