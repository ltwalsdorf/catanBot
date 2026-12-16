"""Fit a board-stable weight consensus and compare it with the single best fit profile."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from itertools import product
from math import exp,log
from pathlib import Path
from subprocess import check_output
import gzip,json

from fit_dense_value import CONTROL,PIN
from planning_winning_offer import policy
import train_discard_horizon as core
from train_planning_v2 import paired,save,scores

BAND=27847000
PANELS={"fit":(BAND,48,"strong"),"fit_strict":(BAND+1000,24,"conservative"),
        "selection":(BAND+2000,72,"strong"),"selection_strict":(BAND+3000,36,"conservative"),
        "screen":(BAND+4000,108,"strong"),"conservative":(BAND+5000,42,"conservative"),
        "mirror":(BAND+6000,256,"mirror"),"strong":(BAND+7000,756,"strong")}
AXES=(
    {"snake.forecast":.24,"snake.synergy":.12,"snake.city":-.22,
     "parameters.diversity":.16,"parameters.production":-.13},
    {"parameters.road_value":.24,"parameters.road_reserve":-.20,
     "parameters.road_award":.21,"parameters.buy_value":-.19,"parameters.army":-.14},
    {"trade_premium.minimum":.14,"trade_premium.opening":-.16,
     "trade_premium.protection":.20,"counteroffer.risk":.18,"parameters.trade":-.13},
)
SHRINK=.30


def init(root,champ,graph):
    core.policy=policy
    core.init(root,champ,graph)


def candidates(c):
    ans={}
    for signs in product((-1,1),repeat=3):
        cfg=deepcopy(c)
        for d,s in zip(AXES,signs):
            for path,w in d.items():
                g,k=path.split(".")
                cfg[g][k]=round(c[g][k]*exp(s*w),7)
        policy(0,0,cfg)
        ans["".join("+" if s>0 else "-" for s in signs)]=cfg
    return ans


def rank(mixed,strict,keys):
    ans={}
    for k in keys:
        a=paired(mixed[k],mixed["incumbent"]);b=paired(strict[k],strict["incumbent"])
        blocks=[paired([r for i,r in enumerate(mixed[k]) if (i//6)%2==j],
                  [r for i,r in enumerate(mixed["incumbent"]) if (i//6)%2==j])["gain"] for j in range(2)]
        clean=not any(x[3] for t in (mixed,strict) for key in (k,"incumbent") for x in t[key])
        ans[k]={"ordinary":a,"strict":b,"halves":blocks,"fitness":.76*a["gain"]+.24*b["gain"]+.20*min(0,b["gain"]),
                "eligible":clean and a["gain"]>=.01 and b["gain"]>=-.05,
                "mass":max(0.,min(blocks))*max(0.,1+4*min(0.,b["gain"])) if clean and b["gain"]>=-.05 else 0.}
    return ans


def consensus(c,pop,r):
    keep=sorted((k for k in pop if r[k]["mass"]>0),key=lambda k:(-r[k]["mass"],k))[:3]
    if len(keep)<2:return None,{}
    total=sum(r[k]["mass"] for k in keep)
    blend={k:(1-SHRINK)*r[k]["mass"]/total for k in keep}
    cfg=deepcopy(c)
    for axis in AXES:
        for path in axis:
            g,k=path.split(".")
            cfg[g][k]=round(exp(SHRINK*log(c[g][k])+sum(w*log(pop[name][g][k])
                                                        for name,w in blend.items())),7)
    policy(0,0,cfg)
    return cfg,blend


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7);a=p.parse_args()
    docs=Path("docs");idx={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    live=(docs/idx[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong incumbent")
    c=json.loads(live);graph=(docs/idx["graph-imitation"]["path"]).read_bytes()
    pop=candidates(c)
    meta=json.loads(json.dumps(dict(experiment="Paired board stability as a weight interpolation rule",
        incumbent=CONTROL,incumbent_config_sha256=PIN,incumbent_config=c,profiles=pop,axes=AXES,
        shrink=SHRINK,panels=PANELS,ruleset="classic-knight-preroll-v1",
        graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        training_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        strong_opponents=[CONTROL,"graph-imitation","planning"],focal_seats=4,six_orders=True,
        ordinary_dice=True,protected=["commit_finish","winning_offer","trade_defense"],
        thresholds={"fit_ordinary":.01,"fit_strict":-.05,"screen":.015,
                    "mirror_lower":-.03,"strong":.02,"strong_lower":0})))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    if any(r.get(k)!=v for k,v in meta.items()):raise ValueError("Invalid checkpoint")
    if r.get("decision"):return
    raw=r.setdefault("raw",{})
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),c,graph)) as pool:
        def panel(k,choices):
            if k not in raw:
                s,n,m=PANELS[k]
                raw[k]=core.run(pool,list(choices.items()),s,n,m,k+"_partial",a.output,r)
                r[k]={j:scores(xs) for j,xs in raw[k].items()}
                save(a.output,r)
                print(k,{j:v["wins"] for j,v in r[k].items()},flush=True)
            return raw[k]
        choices={"incumbent":c,**pop}
        ranks=r["fit_ranks"]=rank(panel("fit",choices),panel("fit_strict",choices),pop)
        k=max(pop,key=lambda j:(ranks[j]["eligible"],ranks[j]["fitness"],j))
        blend,weights=consensus(c,pop,ranks)
        r.update(fit_winner=k,weights=weights,diagnostic_candidate=blend or pop[k])
        frozen={"fit-winner":pop[k]}
        if blend:frozen["consensus"]=blend
        r["locked"]=frozen
        choices={"incumbent":c,**frozen}
        selected=r["selection_ranks"]=rank(panel("selection",choices),panel("selection_strict",choices),frozen)
        active=[k for k in frozen if selected[k]["eligible"]]
        if not active:r["decision"]="reject: no frozen profile passed disjoint selection"
        else:
            name=max(active,key=lambda k:(selected[k]["fitness"],k));cfg=frozen[name]
            r.update(selected=name,candidate=cfg,parameters=cfg["parameters"])
            def gate(k):
                s,n,_=PANELS[k]
                result=r[k]=core.describe(panel(k,{"candidate":cfg,"incumbent":c}),s,n)
                result.pop("results");save(a.output,r)
                return result["paired"],not any(x["unfinished"] for x in result["summary"].values())
            q,ok=gate("screen");gate("conservative")
            if not ok or q["gain"]<.015:r["decision"]="reject: independent screen"
            else:
                m,ok=gate("mirror")
                if not ok or m["ci95"][0]<=-.03:r["decision"]="reject: mirror"
                else:
                    h,ok=gate("strong")
                    r["decision"]="promote" if ok and h["gain"]>=.02 and h["ci95"][0]>0 else "reject: strong"
    z=a.output.with_suffix(".boards.json.gz")
    with z.open("wb") as f,gzip.GzipFile(fileobj=f,mode="wb",filename="",mtime=0) as g:
        g.write(json.dumps(raw,sort_keys=True,separators=(",",":")).encode())
    r["raw_sha256"]=sha256(z.read_bytes()).hexdigest();del r["raw"]
    save(a.output,r);print(r["decision"],flush=True)


if __name__=="__main__":
    main()
