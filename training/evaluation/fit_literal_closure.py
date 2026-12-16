"""Fit literal quote closure from exact same-state candidate and incumbent transfers."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip,json
from pathlib import Path
from random import Random
from subprocess import check_output

from fit_dense_value import CONTROL,PIN
from planning_literal_closure import ARCH,FEATURES,menu,policy,probability
from run import Simulation
from simulator import Action,Offer
from survey_midgame_branches import snapshot
from train_planning_v2 import save
import train_discard_horizon as core
import validate_strong as standard

BAND=26547000
BOARDS=72


def init(root,champ,graph):
    core.policy=policy
    core.init(root,champ,graph)


def closed(st,a,p):
    s=snapshot(st)
    g=s.game;n=len(g.events)
    q=Offer(p,*a.args)
    s.advance(a)
    b,v=s.decision()
    ans=b.choose(v)
    s.advance(ans)
    if ans.kind=="accept":
        b,v=s.decision()
        s.advance(b.choose(v))
    return [int(ans.kind=="accept"),int(any(e.kind=="trade" and e.data==(q,) for e in g.events[n:]))]


def source(job):
    i,p,champ=job;seed=BAND+i
    strict=((i//6+p)%2)==1
    s=Simulation(seed,core.seats_for(champ,seed,p,standard.ORDERS[i%6],strict),resource_observers=True)
    rng=Random(seed*4+p);n=[0,0];chosen=[None,None]
    try:
        for _ in range(18000):
            if s.game.winner is not None:break
            b,v=s.decision();lock=bool(getattr(b,"cert_queue",()))
            a=b.choose(v)
            if v.seat==p:
                rows=menu(b,v,a,lock)
                if rows:
                    phase=int(v.turn>=40)
                    n[phase]+=1
                    if rng.randrange(n[phase])==0:chosen[phase]=(snapshot(s),a,rows,v.turn)
            s.advance(a)
        else:raise RuntimeError("Unfinished source")
        result=[]
        for item in chosen:
            if not item:continue
            st,a,rows,t=item
            q=[]
            for target,x in rows:
                moved=Action("offer",(target,*a.args[1:]))
                q.append([target,x,closed(st,moved,p)])
            result.append([t,a.args[1:],q])
    except KeyError as e:
        if e.args==(19,):return [seed,p,strict,True,n,[]]
        raise
    return [seed,p,strict,False,n,result]


def fit(rows,k):
    import numpy as np
    x=np.array([x for x,y in rows])[:,:k]
    y=np.array([y for x,y in rows])
    w=np.zeros(k)
    penalty=np.full(k,.015);penalty[0]=.0005
    for _ in range(300):
        s=1/(1+np.exp(-np.clip(x@w,-25,25)))
        w-=.8*(x.T@(s-y)/len(y)+penalty*w)
    return [round(float(a),7) for a in w]+[0.]*(len(FEATURES)-k)


def scores(weights,data):
    from math import log
    from collections import Counter
    counts=Counter();loss=0.
    for _,_,strict,censored,_,games in data:
        if censored:continue
        for _,_,rows in games:
            probs=[probability(weights,x) for _,x,_ in rows]
            labels=[y[-1] for _,_,y in rows]
            counts["menus"]+=1
            counts["literal_closures"]+=sum(labels)
            counts["rows"]+=len(rows)
            best=max(range(len(rows)),key=lambda j:(probs[j],j==0,-j))
            counts["top_closes"]+=labels[best]
            counts["anchor_closes"]+=labels[0]
            counts["has_contrast"]+=min(labels)!=max(labels)
            f=.075
            pick=best if probs[best]-probs[0]>=f else 0
            counts["moves_at_floor"]+=pick!=0
            counts["closes_at_floor"]+=labels[pick]
            for p,y in zip(probs,labels):loss-=log(max(1e-8,p if y else 1-p))
    return {"counts":dict(counts),"log_loss":loss/max(1,counts["rows"])}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    docs=Path("docs")
    index={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    live=(docs/index[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong incumbent")
    champ=json.loads(live);g=(docs/index["graph-imitation"]["path"]).read_bytes()
    with ProcessPoolExecutor(7,initializer=init,initargs=(str(docs/"runtime"),champ,g)) as pool:
        data=list(pool.map(source,((i,p,champ) for i in range(BOARDS) for p in range(4)),chunksize=2))
    train=[r for r in data if (r[0]-BAND)%3!=2];held=[r for r in data if (r[0]-BAND)%3==2]
    cases=[(x,y[-1]) for _,_,_,c,_,games in train if not c for _,_,rows in games for _,x,y in rows]
    if not cases:raise ValueError("No closure labels")
    w0,w1=fit(cases,4),fit(cases,len(FEATURES))
    models={key:{**champ,"architecture":ARCH,"literal_closure":{"weights":w,"floor":.075}}
            for key,w in (("static",w0),("context",w1))}
    values={split:{key:scores(w,rows) for key,w in (("static",w0),("context",w1))}
            for split,rows in (("training",train),("held",held))}
    v=values["held"];cc=v["context"]["counts"];sc=v["static"]["counts"]
    supported=(cc.get("has_contrast",0)>=12 and cc.get("moves_at_floor",0)>=8 and
               v["context"]["log_loss"]<v["static"]["log_loss"] and
               cc.get("closes_at_floor",0)>=max(sc.get("closes_at_floor",0),cc.get("anchor_closes",0))+3)
    raw=a.output.with_suffix(".labels.json.gz")
    with raw.open("wb") as f,gzip.GzipFile(fileobj=f,mode="wb",filename="",mtime=0) as z:
        z.write(json.dumps(data,sort_keys=True,separators=(",",":")).encode())
    report=dict(experiment="Exact fixed-offer closure supervised recipient training",source_seed=BAND,
        source_boards=BOARDS,features=FEATURES,partition="whole board offset modulo 3 == 2 held",
        candidate=models["context"],profiles=models,
        qualifying_support=supported,validation_pending=supported,
        decision="diagnostic: predictive gate passed, needs prospective win validation" if supported else
                 "reject: held exact-transfer gate did not support context reranking",
        held_gate={"contrast_menus":12,"moved_menus":8,"additional_exact_closures":3,"lower_held_log_loss":True},
        calibration=values,censored=sum(r[3] for r in data),data_sha256=sha256(raw.read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        model_sha256=PIN,policy_sha256=sha256(Path('training/policies/planning_literal_closure.py').read_bytes()).hexdigest(),
        graph_sha256=sha256(g).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest())
    save(a.output,report)
    print(report["decision"],values,flush=True)


if __name__=="__main__":main()
