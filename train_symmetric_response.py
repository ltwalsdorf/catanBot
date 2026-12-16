"""Fit a shrinkage-weighted symmetric response surface and compare against its best observed corner."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from math import sqrt
from math import exp
from pathlib import Path
from subprocess import check_output
import gzip,json

from fit_dense_value import CONTROL,PIN
from planning_winning_offer import policy
import train_discard_horizon as core
from train_planning_v2 import paired,save,scores

BAND=28147000
PANELS={"fit":(BAND,48,"strong"),"fit_strict":(BAND+1000,24,"conservative"),
        "selection":(BAND+2000,72,"strong"),"selection_strict":(BAND+3000,36,"conservative"),
        "screen":(BAND+4000,108,"strong"),"conservative":(BAND+5000,42,"conservative"),
        "mirror":(BAND+6000,256,"mirror"),"strong":(BAND+7000,756,"strong")}
AXES=(
    {"snake.forecast":.15,"snake.synergy":-.24,"snake.port":.29,
     "snake.floor":.16,"parameters.diversity":-.16},
    {"parameters.city_resources":.25,"parameters.production":.13,
     "parameters.road_value":-.19,"parameters.road_reserve":-.14},
    {"parameters.buy_value":.19,"parameters.army":.20,"parameters.road_award":-.27,
     "cards.knight":-.20},
    {"trade_premium.premium":.24,"trade_premium.scarcity":.20,
     "trade_premium.protection":.15,"counteroffer.risk":.18,"monopoly.patience":.20},
)
# Four orthogonal directions and their negatives. All fit arms see the same boards.
DIRECTIONS=((1,1,1,1),(1,-1,1,-1),(1,1,-1,-1),(1,-1,-1,1))
SHRINK=.65
MIN_REPRODUCIBLE=.005


def config(c, coords):
    cfg=deepcopy(c)
    for axis,x in zip(AXES,coords):
        for path,w in axis.items():
            g,k=path.split(".")
            cfg[g][k]=round(c[g][k]*exp(x*w),7)
    policy(0,0,cfg)
    return cfg



def init(root,champ,graph):
    core.policy=policy
    core.init(root,champ,graph)


def candidates(c):
    return {f"{i}{label}":config(c,tuple(sign*v for v in u))
            for i,u in enumerate(DIRECTIONS) for label,sign in (("+",1),("-", -1))}


def rank(mixed,strict,keys):
    ans={}
    for k in keys:
        a=paired(mixed[k],mixed["incumbent"]);b=paired(strict[k],strict["incumbent"])
        blocks=[paired([r for i,r in enumerate(mixed[k]) if (i//6)%2==j],
                  [r for i,r in enumerate(mixed["incumbent"]) if (i//6)%2==j])["gain"] for j in range(2)]
        clean=not any(x[3] for t in (mixed,strict) for key in (k,"incumbent") for x in t[key])
        ans[k]={"ordinary":a,"strict":b,"halves":blocks,"fitness":.76*a["gain"]+.24*b["gain"]+.20*min(0,b["gain"]),
                "unfinished":not clean,"eligible":clean and a["gain"]>=.01 and b["gain"]>=-.05,
                "mass":max(0.,min(blocks))*max(0.,1+4*min(0.,b["gain"])) if clean and b["gain"]>=-.05 else 0.}
    return ans


def consensus(c,pop,r):
    # Estimate signed local derivatives by paired differences. Disagreement
    # between two order-balanced ordinary halves discounts the fitted effect.
    # The strict response influences direction but cannot establish one alone.
    effects=[]; details=[]
    for i in range(4):
        hi,lo=r[f"{i}+"],r[f"{i}-"]
        d=[(x-y)/2 for x,y in zip(hi["halves"],lo["halves"])]
        strict=(hi["strict"]["gain"]-lo["strict"]["gain"])/2
        mean=sum(d)/2
        stable=(min(abs(d[0]),abs(d[1])) if d[0]*d[1]>0 else 0)
        effect=(.8*stable*(1 if mean>0 else -1)+.2*strict
                if stable>=MIN_REPRODUCIBLE and not hi["unfinished"] and not lo["unfinished"] else 0.)
        effects.append(effect)
        details.append({"ordinary_halves":d,"strict":strict,"effect":effect})
    gradient=[sum(d[j]*z for d,z in zip(DIRECTIONS,effects))/4 for j in range(4)]
    norm=sqrt(sum(x*x for x in gradient))
    coords=[x*SHRINK/norm for x in gradient] if norm and norm>=MIN_REPRODUCIBLE/2 else []
    return (config(c,coords) if coords else None),{"directions":details,"gradient":gradient,"coordinates":coords}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7);a=p.parse_args()
    docs=Path("docs");idx={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    live=(docs/idx[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong incumbent")
    c=json.loads(live);graph=(docs/idx["graph-imitation"]["path"]).read_bytes()
    pop=candidates(c)
    meta=json.loads(json.dumps(dict(experiment="Order-balanced symmetric response surface with shrinkage",
        incumbent=CONTROL,incumbent_config_sha256=PIN,incumbent_config=c,profiles=pop,axes=AXES,
        design=DIRECTIONS,shrink=SHRINK,min_reproducible=MIN_REPRODUCIBLE,panels=PANELS,ruleset="classic-knight-preroll-v1",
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
        r.update(fit_winner=k,response=weights,diagnostic_candidate=blend or pop[k])
        frozen={"fit-winner":pop[k]}
        if blend:frozen["response-step"]=blend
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
