"""Train seat-specific market policy by paired tests on heterogeneous tables."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from subprocess import check_output
from time import perf_counter
from planning_partner_condition import ARCH,policy
from simulator import Action
from run import Simulation
from train_planning_v2 import save,scores,paired
import train_discard_horizon as ordinary
import validate_strong as standard

ID="planning-robust-evolution-70"
PIN="be57a94d82ebab00aa8c2f4fb9cb51b610ec8737d13ad8601e1ebede90aee13d"
STYLE_ORDERS=tuple(permutations(("cautious","flexible","neutral")))
MODES=("style_fit","style_held","natural")
AUDIT_PREFIX=14661000


class Flexible:
    """Independent synthetic style: tolerate a small price for useful resources."""
    def __init__(self,bot):
        self.bot=bot

    def observe(self,v):
        self.bot.observe(v)

    def choose(self,v):
        a=self.bot.choose(v)
        o=v.offer
        if o is None or v.scores[o.maker if o.maker!=v.seat else o.target]>7:
            return a
        kinds={x.kind for x in v.actions}
        if a.kind in ("reject","counter","cancel") and kinds.intersection(("accept","confirm")):
            other,give,take=(o.target,o.give,o.take) if o.maker==v.seat else (o.maker,o.take,o.give)
            if 0<sum(give)-sum(take)<=2 and sum(v.hand)>=5:
                if self.bot.own_value(v,other,give,take)>-.11:
                    return Action("accept" if "accept" in kinds else "confirm")
        return a


def init(runtime,control,graph):
    global control_config
    control_config=control
    ordinary.policy=policy
    ordinary.init(runtime,control,graph)


def make(control,tune,mode):
    c=deepcopy(control)
    c.update(architecture=ARCH,partner_condition={"mode":mode,"tune":tune,"evidence":2})
    return c


def parties(cfg,seed,focal,i):
    order=iter(STYLE_ORDERS[i%6])
    labels=[]
    bots=[]
    for s in range(4):
        label="focal" if s==focal else next(order)
        b=policy(seed*4+s,s,cfg if s==focal else control_config)
        bots.append(ordinary.Conservative(b) if label=="cautious" else Flexible(b) if label=="flexible" else b)
        labels.append(label)
    return bots,labels


def play(job):
    n,c,seed,i,style=job
    if not style:
        return (*ordinary.play((n,c,seed,i%6,"strong")), {})
    wins=unfinished=vp=0
    count=Counter()
    for focal in range(4):
        bots,labels=parties(c,seed,focal,i)
        flow=Simulation(seed,bots,resource_observers=True)
        actor=bots[focal]
        for _ in range(20000):
            g=flow.game
            if g.winner is not None:
                break
            b,v=flow.decision()
            a=b.choose(v)
            o=v.offer
            if v.seat==focal:
                rival=None
                if a.kind in ("offer","counter"):
                    rival=a.args[0]
                elif o is not None:
                    rival=o.target if o.maker==focal else o.maker
                if rival is not None and rival!=focal:
                    label=labels[rival]
                    ev,p=actor.prices.evidence(rival,v.turn) if hasattr(actor,"prices") else (0,0)
                    stage="sparse" if ev<2 else "observed"
                    if hasattr(actor,"active") and actor.active(v,rival):
                        count[f"{label}/{stage}/adjusted_{a.kind}"]+=1
                    count[f"{label}/choices/{a.kind}"]+=1
            offset=len(g.events)
            flow.advance(a)
            for event in g.events[offset:]:
                if event.kind!="trade":continue
                o=event.data[0]
                if focal not in (o.maker,o.target):continue
                rival,delta=(o.target,sum(o.take)-sum(o.give)) if focal==o.maker else (o.maker,sum(o.give)-sum(o.take))
                label=labels[rival]
                count[f"{label}/confirmed/count"]+=1
                count[f"{label}/confirmed/net"]+=delta
                count[f"{label}/confirmed/premium_cards"]+=max(0,delta)
        wins+=g.winner==focal
        unfinished+=g.winner is None
        vp+=g.score(focal,True)
    return n,[seed,wins,4,unfinished,vp],dict(count)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    started=perf_counter()
    catalog={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    b=(a.pages/catalog[ID]["path"]).read_bytes()
    assert sha256(b).hexdigest()==PIN
    c=json.loads(b)
    graph=(a.pages/catalog["graph-imitation"]["path"]).read_bytes()
    schedule={"style_fit":(14611000,42),"style_held":(14612500,54),"natural":(14614000,48),
              "screen":(14621000,108),"conservative":(14631000,108),"mirror":(14641000,256),"strong":(14651000,756)}
    if a.smoke:schedule={k:(s+5000000,2) for k,(s,_) in schedule.items()}
    assert sum(x[1] for x in schedule.values())==len({i for s,n in schedule.values() for i in range(s,s+n)})
    arms={f"{t}-{m}":make(c,t,m) for t,m in (("selective","quiet"),("selective","always"),
           ("extractive","responsive"),("extractive","always"))}
    opponents={"screen":["exact "+ID,"graph-imitation","planning"],"mirror":[ID]*3}
    report=dict(experiment="Seat-targeted negotiation specialists: heterogeneous public style cues, matched always-on controls",
        incumbent=ID,incumbent_config=c,incumbent_config_sha256=PIN,incumbent_architecture=c["architecture"],
        pages_revision=check_output(["git","-C",str(a.pages),"rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","-C",str(a.pages),"rev-parse","HEAD:docs"],text=True).strip(),
        graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[ID,"graph-imitation","planning"],
        rules=dict(schedule=schedule,opponents=opponents,normal_dice=True,fit_min_vs_incumbent=.012,
                   fit_min_vs_always=.006,natural_floor=-.012,screen=.015,mirror_lower=-.03,strong=.02,
                   recent_turns=36,style_labels_never_visible_to_focal=True,
                   styles=list(STYLE_ORDERS),condition="Two positive-price decisions; recent public refusals and completed purchases only"),
        smoke=a.smoke,candidate=None)
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        pop={"incumbent":c,**arms}
        comparison={}
        for k in MODES:
            s,n=schedule[k]
            rows={i:[] for i in pop}
            stats={i:Counter() for i in pop}
            raw_metrics={i:[] for i in pop}
            jobs=((name,cfg,s+i,i,k!="natural") for i in range(n) for name,cfg in pop.items())
            for j,(name,row,x) in enumerate(pool.map(play,jobs,chunksize=2),1):
                rows[name].append(row)
                stats[name].update(x)
                raw_metrics[name].append([row[0],x])
                if j%50==0:print(k,j,"of",n*len(pop),flush=True)
            for r in rows.values():
                assert [x[0] for x in r]==list(range(s,s+n)) and not any(x[3] for x in r)
            comparison[k]={name:paired(row,rows["incumbent"]) for name,row in rows.items() if name!="incumbent"}
            for name in ("selective-quiet","extractive-responsive"):
                comparison[k][name]["vs_always"]=paired(rows[name],rows[name.split("-")[0]+"-always"])
            report[k]=dict(summary={name:scores(row) for name,row in rows.items()},comparison=comparison[k],
                           counters=stats,results=rows,board_counters=raw_metrics)
            save(a.output,report)
            print(k,{t:v["wins"] for t,v in report[k]["summary"].items()},flush=True)
        elig=[]
        for name in ("selective-quiet","extractive-responsive"):
            fit= comparison["style_fit"][name]
            held=comparison["style_held"][name]
            natural=comparison["natural"][name]
            if a.smoke or (fit["gain"]>=0 and fit["vs_always"]["gain"]>=0 and held["gain"]>=.012
                           and held["vs_always"]["gain"]>=.006 and natural["gain"]>=-.012):
                elig.append(name)
        if not elig:
            report["decision"]="reject: conditional trade selection did not beat both baselines and clear the natural-table floor"
        else:
            name=max(elig,key=lambda k: comparison["style_held"][k]["gain"]+.5*comparison["natural"][k]["gain"])
            candidate=arms[name]
            report.update(candidate=candidate,selected=name,parameters=candidate["parameters"])
            save(a.output,report)
            def gate(k,mode):
                b,n=schedule[k]
                rows=ordinary.run(pool,[("candidate",candidate),("incumbent",c)],b,n,mode,k+"_partial",a.output,report)
                report[k]=ordinary.describe(rows,b,n);save(a.output,report)
                print(k,report[k]["paired"],flush=True)
                return report[k]["paired"],any(x["unfinished"] for x in report[k]["summary"].values())
            s,u=gate("screen","strong")
            gate("conservative","conservative")
            if not a.smoke and (s["gain"]<.015 or u):
                report["decision"]="reject: insufficient gain in champion screen"
            else:
                m,u=gate("mirror","mirror")
                if not a.smoke and (m["ci95"][0]<=-.03 or u):
                    report["decision"]="reject: incumbent mirror guardrail"
                else:
                    t,u=gate("strong","strong")
                    report["decision"]="smoke only" if a.smoke else (
                        "promote" if t["gain"]>=.02 and t["ci95"][0]>0 and not u else "reject: no verified independent gain")
    report["wall_seconds"]=round(perf_counter()-started,2)
    save(a.output,report)
    print(report["decision"],flush=True)

if __name__=="__main__":main()
