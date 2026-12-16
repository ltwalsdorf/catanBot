"""Select jointly tuned growth and ordinary trade-pricing profiles on paired games."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from fit_dense_value import CONTROL, PIN
from copy import deepcopy
from math import exp
from planning_winning_offer import policy
import train_discard_horizon as core
from train_planning_v2 import paired, save, scores

BAND=29147000
PANELS={"fit":(BAND,54,"strong"),"fit_strict":(BAND+1000,30,"conservative"),
        "screen":(BAND+2000,108,"strong"),"conservative":(BAND+3000,36,"conservative"),
        "mirror":(BAND+4000,256,"mirror"),"strong":(BAND+5000,756,"strong")}



def init(root, champ, graph):
    core.policy=policy
    core.init(root,champ,graph)


# Axes are deliberately restricted to existing, deployed, supported settings.
# Monetary trade prices use different signs without weakening hard trade defense.
PACE = {"parameters.road_value": .20, "parameters.road_reserve": -.17,
        "parameters.buy_value": -.11, "parameters.city_resources": -.18,
        "parameters.diversity": .10}
PRICE = {"trade_premium.minimum": .16, "trade_premium.premium": .30,
         "trade_premium.scarcity": .20, "trade_premium.protection": .13,
         "counteroffer.risk": .21}

def perturb(champ, development, price):
    cfg=deepcopy(champ)
    for axis,sign in ((PACE,development),(PRICE,price)):
        for field,log_step in axis.items():
            group,name=field.split(".")
            cfg[group][name]=round(cfg[group][name]*exp(sign*log_step),7)
    policy(0,0,cfg)
    return cfg


def candidates(champ):
    return {f"{g}-{p}":perturb(champ,x,y)
            for g,x in (("expand",1),("develop",-1))
            for p,y in (("repriced",1),("liquid",-1))}


def fit(ordinary,strict):
    out={}
    for k in ordinary:
        if k=="incumbent":continue
        a,b=(paired(x[k],x["incumbent"]) for x in (ordinary,strict))
        blocks=[paired([r for i,r in enumerate(ordinary[k]) if (i//6)%2==j],
                       [r for i,r in enumerate(ordinary["incumbent"]) if (i//6)%2==j])["gain"]
                for j in range(2)]
        clean=not any(scores(p[j])["unfinished"] for p in (ordinary,strict) for j in (k,"incumbent"))
        out[k]=dict(ordinary=a,strict=b,ordinary_order_blocks=blocks,
                    fitness=.60*a["gain"]+.20*min(blocks)+.20*b["gain"],
                    eligible=clean and a["gain"]>=.01 and b["gain"]>=-.04 and min(blocks)>=-.025)
    return out


def main():
    a=ArgumentParser(description=__doc__)
    a.add_argument("--pages",type=Path,default=Path("docs"))
    a.add_argument("--output",type=Path,required=True)
    a.add_argument("--workers",type=int,default=7)
    a=a.parse_args()
    bot_index={r["id"]: r for r in json.loads((a.pages/"bots.json").read_text())}
    live=(a.pages/bot_index[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong champion checkpoint")
    champ=json.loads(live)
    graph=(a.pages/bot_index["graph-imitation"]["path"]).read_bytes()
    models=candidates(champ)
    meta=json.loads(json.dumps(dict(
        experiment="2 × 2 economy tempo and negotiation pricing, with policy selection penalizing weak ordinary order blocks",
        incumbent=CONTROL,incumbent_config=champ,incumbent_config_sha256=PIN,
        simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        policy_sha256=sha256(Path("planning_winning_offer.py").read_bytes()).hexdigest(),
        graph_sha256=sha256(graph).hexdigest(),pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        profiles=models, axes={"pace":PACE,"price":PRICE}, training_sha256=sha256(Path(__file__).read_bytes()).hexdigest(), rules=dict(panels=PANELS,focal_seats=4,six_opponent_orders=True,normal_dice=True,
            same_runtime=True,protect_winning_proofs=True,fit_ordinary_gain=.010,fit_strict_floor=-.04,fit_order_block_floor=-.025,screen_gain=.015,mirror_floor=-.03,strong_gain=.02,
            strong_lower_floor=0))))
    report=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    if any(report.get(k)!=v for k,v in meta.items()):raise ValueError("Invalid checkpoint")
    if report.get("decision"):return
    raw=report.setdefault("raw",{})
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,
          initargs=(str(a.pages/"runtime"),champ,graph)) as pool:
        def panel(k,arms):
            if k not in raw:
                s,n,m=PANELS[k]
                raw[k]=core.run(pool,list(arms.items()),s,n,m,k+"_partial",a.output,report)
                report[k]={j:scores(xs) for j,xs in raw[k].items()}
                save(a.output,report)
                print(k,{j:v["wins"] for j,v in report[k].items()},flush=True)
            return raw[k]
        choices={"incumbent":champ,**models}
        rank=report["fit_ranks"]=fit(panel("fit",choices),panel("fit_strict",choices))
        order=sorted(rank,key=lambda k:(-rank[k]["fitness"],k))
        eligible=[k for k in order if rank[k]["eligible"]]
        report["diagnostic_candidate"]=models[order[0]]
        if not eligible:
            report["decision"]="reject: no tempo/price profile cleared locked fit controls"
        else:
            label=eligible[0]
            selected=models[label]
            report.update(selected=label,candidate=selected,parameters=selected["parameters"])
            finalists={"incumbent":champ,"candidate":selected}
            def gate(k):
                s,n,_=PANELS[k]
                report[k]=core.describe(panel(k,finalists),s,n)
                report[k].pop("results")
                save(a.output,report)
                return report[k]["paired"],not any(x["unfinished"] for x in report[k]["summary"].values())
            s,ok=gate("screen")
            gate("conservative")
            if not ok or s["gain"]<.015:
                report["decision"]="reject: champion screen"
            else:
                m,ok=gate("mirror")
                if not ok or m["ci95"][0]<=-.03:
                    report["decision"]="reject: mirror guardrail"
                else:
                    q,ok=gate("strong")
                    report["decision"]="promote" if ok and q["gain"]>=.02 and q["ci95"][0]>0 else "reject: strong holdout"
    z=a.output.with_suffix(".boards.json.gz")
    with z.open("wb") as stream,gzip.GzipFile(fileobj=stream,mode="wb",filename="",mtime=0) as g:
        g.write(json.dumps(raw,sort_keys=True,separators=(",",":")).encode())
    report["raw_sha256"]=sha256(z.read_bytes()).hexdigest()
    del report["raw"]
    save(a.output,report)
    print(report["decision"],flush=True)


if __name__=="__main__":
    main()
