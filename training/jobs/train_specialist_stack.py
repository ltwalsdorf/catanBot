"""Full-factorial fit of disjoint frozen specialists against the best singleton."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from subprocess import check_output

from audit_port_bridge import summary
from fit_dense_value import CONTROL,PIN
from planning_specialist_stack import ARCH,policy
from planning_pace_response import policy as pace_policy
from planning_trade_memory import policy as memory_policy
from planning_robber_duration import policy as duration_policy
from run import Simulation
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core
import validate_strong as standard

SOURCE={
    "memory":("challengers/166/challenger-166-trade-memory.json","trade_memory",memory_policy),
    "pace":("challengers/169/challenger-169-pace-response.json","pace_response",pace_policy),
    "duration":("challengers/164/challenger-164-robber-duration.json","robber_duration",duration_policy),
}
PANELS=dict(fit_mixed=(18951000,24,"strong"),fit_strict=(18952000,18,"conservative"),
    fit_mirror=(18953000,12,"mirror"), screen=(18961000,108,"strong"),
    conservative=(18971000,108,"conservative"),mirror=(18981000,256,"mirror"),
    strong=(18991000,756,"strong"))
MASKS=tuple("".join(m) for m in product("01",repeat=3))

def init(root,c,graph):
    core.policy=policy;core.init(root,c,graph)

def model(c,modules,code):
    assert code in MASKS
    return {**c,"architecture":ARCH,"specialist_stack":
            {**modules,"enabled":[x=="1" for x in code]}}

def parity(data,configs,job):
    seed,p,code=job
    c=data["base"];other=c if code=="000" else data[code]
    factory=policy if code=="000" else SOURCE[("memory","pace","duration")[code.index("1")]][2]
    sims=[]
    for i in range(2):
        seats=core.seats_for(configs[code],seed,p,standard.ORDERS[seed%6])
        if i:seats[p]=factory(seed*4+p,p,other)
        sims.append(Simulation(seed,seats,resource_observers=True))
    x,y=sims
    for steps in range(20000):
        if x.game.winner is not None or y.game.winner is not None:
            assert x.game.winner==y.game.winner and x.game.winner is not None
            return [seed,p,code,steps,x.game.winner]
        a,v=x.decision();b,w=y.decision()
        assert v==w
        first,second=a.choose(v),b.choose(w)
        assert first==second,(v.turn,code,first,second)
        x.advance(first);y.advance(second)
    raise RuntimeError("Unfinished parity run")

def audit(cfgs,job):
    mode,i,seed,p=job
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[i%6]
    result={}
    for label,c in cfgs:
        sim=Simulation(seed,core.seats_for(c,seed,p,lineup,mode=="strict"),resource_observers=True)
        g=sim.game;counts=Counter();changed=[]
        for _ in range(20000):
            if g.winner is not None:break
            b,v=sim.decision();a=b.choose(v)
            if v.seat==p:
                proof=bool(b.last_certificate or b.last_winning_quote)
                marks=[getattr(b,f"{k}_info",None) for k in ("memory","pace","duration")]
                if proof:assert not any(marks);counts["protected"]+=1
                edits=[]
                if marks[0]:
                    anchor,actual,signal=marks[0]
                    counts["memory_menus"]+=1
                    if a.kind=="offer" and a!=anchor:
                        counts["memory_edits"]+=1;edits.append("memory")
                for k,info in zip(("pace","duration"),marks[1:]):
                    if info:
                        old,new,*_=info
                        counts[f"{k}_menus"]+=1
                        if old!=new:
                            assert new==a and a in v.actions
                            counts[f"{k}_edits"]+=1;edits.append(k)
                assert len(edits)<=1
                if edits:changed.append([v.turn,a.kind,a.args,*edits])
            sim.advance(a)
        assert g.winner is not None
        result[label]=dict(won=int(g.winner==p),**counts,**summary(g,p),changes=changed)
    return [seed,i%6,p,mode,result]

def measure(samples,code,ref):
    w={"mixed":.65,"strict":.2,"mirror":.15}
    return sum(weight*paired(samples[k][code],samples[k][ref])["gain"] for k,weight in w.items())

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes();assert sha256(raw).hexdigest()==PIN
    c=json.loads(raw);cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    donor={};modules={};sources={}
    for i,(name,(s,k,_)) in enumerate(SOURCE.items()):
        data=(Path("experiments")/s).read_bytes()
        item=json.loads(data)
        assert item["incumbent_config_sha256"]==PIN
        d=item["diagnostic_candidate"]
        assert d["parameters"]==c["parameters"]
        assert all(d[z]==c[z] for z in c if z not in ("architecture","experiment"))
        donor["".join("1" if i==j else "0" for j in range(3))]=d
        modules[name]=d[k]
        sources[name]=dict(file=s,sha256=sha256(data).hexdigest())
    meta=dict(experiment=170,objective=__doc__,incumbent=CONTROL,incumbent_config=c,
        incumbent_config_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,sources=sources,modules=modules,mask_order=list(SOURCE))
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision"):return
    population={mask:model(c,modules,mask) for mask in MASKS}
    population_fit={k:v for k,v in population.items() if k!="000"}
    population_fit["incumbent"]=c
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                             initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        if "singleton_parity" not in r:
            r["singleton_parity"]=list(pool.map(partial(parity,{"base":c,**donor},population),
                [(18949000+i,p,k) for i,k in enumerate(("000","100","010","001")) for p in range(4)],chunksize=2))
            save(a.output,r)
        print("singleton parity",len(r["singleton_parity"]),flush=True)
        def sample(k,models):
            seed,n,mode=PANELS[k];key=k+"_raw"
            if key not in r:
                r[key]=core.run(pool,list(models.items()),seed,n,mode,k+"_partial",a.output,r)
                r[k]={h:scores(v) for h,v in r[key].items()}
                save(a.output,r)
                print(k,{h:v["wins"] for h,v in r[k].items()},flush=True)
            return r[key]
        samples={m:sample("fit_"+m,population_fit) for m in ("mixed","strict","mirror")}
        ranks={k:measure(samples,k,"incumbent") for k in population_fit if k!="incumbent"}
        single=max((k for k in ranks if sum(map(int,k))==1),key=ranks.get)
        fit={}
        for k in ranks:
            if sum(map(int,k))<2:continue
            ablations=[k[:i]+"0"+k[i+1:] for i in range(3) if k[i]=="1"]
            main=paired(samples["mixed"][k],samples["mixed"]["incumbent"])["gain"]
            mirror=paired(samples["mirror"][k],samples["mirror"]["incumbent"])["gain"]
            fit[k]=dict(raw=ranks[k],against_best_single=measure(samples,k,single),
                        against_ablations={z:measure(samples,k,z) for z in ablations},
                        mixed=main,mirror=mirror)
        def key(x):
            z=fit[x]
            return min(z["raw"],z["against_best_single"],*z["against_ablations"].values())
        m=max(fit,key=key)
        cand=population[m];control=population[single]
        r.update(ranks=ranks,selection=fit,selected_mask=m,best_single=single,
                 diagnostic_candidate=cand,single_control=control,candidate=None)
        save(a.output,r)
        print("fit",ranks,fit,flush=True)
        if key(m)>0 and fit[m]["mixed"]>0 and fit[m]["mirror"]>=-.035:
            for k in ("screen","conservative","mirror","strong"):
                configs={"candidate":cand,"incumbent":c}
                if k in ("screen","conservative"):configs["control"]=control
                rows=sample(k,configs);seed,n,_=PANELS[k]
                r[k]=core.describe({h:rows[h] for h in ("candidate","incumbent")},seed,n)
                if "control" in rows:r[k]["vs_control"]=paired(rows["candidate"],rows["control"])
                save(a.output,r)
                d=r[k]["paired"];unfinished=any(z["unfinished"] for z in r[k]["summary"].values())
                if k=="screen":r["screen_failed"]=(unfinished or d["gain"]<.015 or r[k]["vs_control"]["gain"]<=0)
                if k=="conservative" and r["screen_failed"]:r["decision"]="reject: independent screen";break
                if k=="mirror" and (unfinished or d["ci95"][0]<=-.03):r["decision"]="reject: mirror";break
                if k=="strong":
                    r["decision"]="promote" if not unfinished and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: strong"
                    if r["decision"]=="promote":r.update(candidate=cand,parameters=cand["parameters"])
        else:r["decision"]="reject: stacked policy did not improve enough over champion and matched ablations"
        r["audit"]={}
        for j,mode in enumerate(("mixed","strict","mirror")):
            jobs=[(mode,i,19001000+100*j+i,f) for i in range(12) for f in range(4)]
            rs=list(pool.map(partial(audit,[("candidate",cand),("incumbent",c),("control",control)]),jobs,chunksize=2))
            calc={k:Counter() for k in ("candidate","incumbent","control")}
            for _,_,_,_,g in rs:
                for k,z in g.items():calc[k].update({key:v for key,v in z.items() if isinstance(v,int)})
            r["audit"][mode]=dict(rows=rs,totals={k:dict(z) for k,z in calc.items()})
            print(mode,{k:[z["won"],z["memory_edits"],z["pace_edits"],z["duration_edits"]] for k,z in calc.items()},flush=True)
    save(a.output,r)
    print(r["decision"],flush=True)
if __name__=="__main__":main()
