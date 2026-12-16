"""Train separate markup policies when looking for a buyer and when responding to known demand."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from fit_dense_value import CONTROL,PIN
from planning_split_premium import ARCH,policy
from audit_port_bridge import summary
from run import Simulation
import validate_strong as standard
from functools import partial
import train_discard_horizon as core
from train_planning_v2 import paired,save,scores

PROFILES={
    "firm":dict(minimum=1.48,premium=1.05,scarcity=.62,protection=2.05),
    "market":dict(minimum=.83,premium=.47,scarcity=1.31,protection=1.37),
}
PAIRS={"firm-firm":("firm","firm"),"market-market":("market","market"),
       "firm-market":("firm","market"),"market-firm":("market","firm")}
PANELS=dict(fit_mixed=(23147000,36,"strong"),fit_strict=(23148000,24,"conservative"),
            screen=(23161000,108,"strong"),conservative=(23171000,108,"conservative"),
            mirror=(23181000,256,"mirror"),strong=(23191000,756,"strong"))


def build(base,pair):
    c=deepcopy(base)
    c.pop("experiment",None)
    c.update(architecture=ARCH,split_premium=dict(zip(("open","reply"),
                    (deepcopy(PROFILES[k]) for k in pair))))
    policy(1,0,c)
    return c


def audit(c,job):
    mode,i,seed,p=job
    sim=Simulation(seed,core.seats_for(c,seed,p,standard.ORDERS[i%6],mode=="conservative"),
                   resource_observers=True)
    g=sim.game
    for _ in range(20000):
        if g.winner is not None:break
        b,v=sim.decision()
        sim.advance(b.choose(v))
    assert g.winner is not None
    return [seed,p,summary(g,p),list(getattr(sim.bots[p],"premium_menus",()))]



def init(root,control,graph):
    core.policy=policy
    core.init(root,control,graph)


def ranks(panels):
    out={}
    for name in ("firm-market","market-firm"):
        controls=("incumbent","firm-firm","market-market")
        labels=(name,*controls)
        q={m:{k:paired(rows[name],rows[k])["gain"] for k in controls} for m,rows in panels.items()}
        average={k:.75*q["mixed"][k]+.25*q["strict"][k] for k in controls}
        edge_vs_uniform_average={}
        for m,rows in panels.items():
            rates={k:scores(rows[k])["rate"] for k in labels}
            edge_vs_uniform_average[m]=rates[name]-.5*(rates["firm-firm"]+rates["market-market"])
        finite=all(not x[3] for p in panels.values() for k in labels for x in p[k])
        score=min(average.values())
        out[name]=dict(gains=q,weighted_gains=average,edge_vs_uniform_average=edge_vs_uniform_average,fitness=score,
            eligible=finite and q["mixed"]["incumbent"]>0 and q["strict"]["incumbent"]>=-.04 and score>0)
    return out


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--pages",required=True,type=Path)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--workers",type=int,default=7)
    a=ap.parse_args()
    sha=lambda x:sha256(x).hexdigest()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes()
    assert sha(raw)==PIN
    base=json.loads(raw)
    cat={b["id"]:b for b in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/cat["graph-imitation"]["path"]).read_bytes()
    arms={"incumbent":base,**{k:build(base,pair) for k,pair in PAIRS.items()}}
    assert len({n for s,b,_ in PANELS.values() for n in range(s,s+b)})==sum(b for s,b,_ in PANELS.values())
    meta=dict(experiment=212,objective=__doc__,incumbent=CONTROL,incumbent_config=base,
        incumbent_config_sha256=PIN,graph_sha256=sha(graph),simulator_sha256=sha(Path("simulator.py").read_bytes()),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=PANELS,profiles=PROFILES,fit_population=arms,
        design="Separate the acceptance floor, markup, scarcity and protection coefficients of proactive premium proposals and replies to a visible payment bundle. Test both crossovers against full incumbent and both corresponding uniform profiles. Preserve ordinary offer threshold, protected winning logic, high-score tactics, and trade confirmation. Count actual confirmed deals, not promises, in an independent descriptive audit.")
    meta=json.loads(json.dumps(meta))
    report=json.loads(a.output.read_text()) if a.output.exists() else meta.copy()
    assert all(report.get(k)==v for k,v in meta.items())
    if report.get("decision") and report.get("trade_audit"):return
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
                             initargs=(str(a.pages/"runtime"),base,graph)) as pool:
        def sample(k,models):
            s,n,m=PANELS[k];rk=k+"_raw"
            if rk not in report:
                report[rk]=core.run(pool,list(models.items()),s,n,m,k+"_partial",a.output,report)
                report[k]={name:scores(rows) for name,rows in report[rk].items()}
                save(a.output,report)
            print(k,{name:scores(rows)["wins"] for name,rows in report[rk].items()},flush=True)
            return report[rk]
        panels={m:sample("fit_"+m,arms) for m in ("mixed","strict")}
        metrics=report["fit_ranks"]=ranks(panels)
        order=sorted(metrics,key=lambda k:(-metrics[k]["fitness"],k))
        chosen=next((k for k in order if metrics[k]["eligible"]),None)
        diagnostic=chosen or order[0]
        report.update(selected=chosen,diagnostic_candidate=arms[diagnostic],candidate=None)
        save(a.output,report)
        print("selection",chosen,metrics,flush=True)
        if chosen is None:
            report["decision"]="reject: no split policy beat all three fit controls"
        else:
            for k in ("screen","conservative","mirror","strong"):
                s,n,_=PANELS[k]
                rows=sample(k,{"candidate":arms[chosen],"incumbent":base})
                report[k]=z=core.describe(rows,s,n)
                save(a.output,report)
                d=z["paired"];unfinished=any(x["unfinished"] for x in z["summary"].values())
                if k=="screen":
                    report["screen_failed"]=unfinished or d["gain"]<.015
                if k=="conservative" and report["screen_failed"]:
                    report["decision"]="reject: independent screen";break
                if k=="mirror" and (unfinished or d["ci95"][0]<=-.03):
                    report["decision"]="reject: mirror";break
                if k=="strong":
                    report["decision"]="promote" if not unfinished and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: strong"
                    if report["decision"]=="promote":
                        report.update(candidate=arms[chosen],parameters=arms[chosen]["parameters"])
        if "trade_audit" not in report:
            data={}
            for j,mode in enumerate(("strong","conservative")):
                data[mode]={}
                for key in (diagnostic,"incumbent"):
                    jobs=[(mode,i,23201000+j*100+i,f) for i in range(12) for f in range(4)]
                    rs=list(pool.map(partial(audit,arms[key]),jobs,chunksize=2))
                    stats={k:sum(x[2][k] for x in rs) for k in rs[0][2]}
                    counts=[sum(x[3][i] for x in rs) for i in range(2)] if key!= "incumbent" else None
                    data[mode][key]={"rows":rs,"totals":stats,"premium_menus":counts}
            report["trade_audit"]=data
    save(a.output,report)
    print(report["decision"],flush=True)


if __name__=="__main__":main()
