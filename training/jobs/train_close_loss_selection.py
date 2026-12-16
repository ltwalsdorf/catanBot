"""Compare win-only policy selection with the same search plus terminal point margin."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from itertools import product
from math import exp
from pathlib import Path
from subprocess import check_output
import gzip
import json

from fit_dense_value import CONTROL,PIN
from planning_winning_offer import policy
import train_discard_horizon as core
from train_planning_v2 import paired,save,scores

BAND=27247000
PANELS={"fit":(BAND,42,"strong"),"fit_strict":(BAND+1000,24,"conservative"),
        "selection":(BAND+2000,72,"strong"),"selection_strict":(BAND+3000,36,"conservative"),
        "screen":(BAND+4000,108,"strong"),"conservative":(BAND+5000,42,"conservative"),
        "mirror":(BAND+6000,256,"mirror"),"strong":(BAND+7000,756,"strong")}
# Four coupled phase profiles. Sign product +1 gives an eight-arm half-fraction:
# every pair of factors is balanced, and main effects are not aliased with two-way
# interactions. No claim is made to identify individual causal coefficients.
AXES=(
    {"parameters.production":.17,"parameters.diversity":-.16,
     "snake.forecast":.20,"snake.synergy":-.15},
    {"parameters.road_value":.18,"parameters.road_reserve":-.14,
     "parameters.city_resources":-.18,"parameters.buy_value":-.16,"parameters.road_award":.21},
    {"trade_premium.minimum":.15,"trade_premium.scarcity":.14,
     "trade_premium.protection":.19,"counteroffer.risk":.22},
    {"parameters.robber":.21,"cards.plenty":.24,"monopoly.denial":.17,
     "monopoly.patience":-.16},
)
# In fits a gain of 1 point per losing game is worth 3 win percentage points.
CLOSE_LOSS_GAIN=.03


def init(root,champ,graph):
    core.policy=policy
    core.init(root,champ,graph)


def model(base,signs):
    if len(signs)!=4 or any(s not in (-1,1) for s in signs):
        raise ValueError("Invalid phase signs")
    cfg=deepcopy(base)
    for s,axis in zip(signs,AXES):
        for path,d in axis.items():
            g,k=path.split(".")
            cfg[g][k]=round(base[g][k]*exp(s*d),7)
    # Instantiate to validate all untouched/fitted fields before games begin.
    policy(1,0,cfg)
    return cfg


def candidates(base):
    return {"".join("+" if s>0 else "-" for s in signs):model(base,signs)
            for signs in product((-1,1),repeat=4) if sum(s<0 for s in signs)%2==0}


def loser_points(rows):
    # Each archived row records focal wins and sum of final focal scores.
    # In this ruleset a winner sometimes exceeds 10 on a +2 award, so this
    # subtract-10 proxy retains any winning overshoot. We run exact losing-score
    # arithmetic using our row runner below instead of silently using that proxy.
    losses=sum(row[2]-row[1]-row[3] for row in rows)
    return sum(row[5] for row in rows)/max(1,losses)


def play(job):
    name,cfg,seed,order,mode=job
    from run import simulate
    import validate_strong as standard
    lineup=("incumbent",)*3 if mode=="mirror" else standard.ORDERS[order]
    wins=unfinished=vp=lost_vp=0
    for focal in range(4):
        seats=core.seats_for(cfg,seed,focal,lineup,mode=="conservative")
        g,_=simulate(seed,bots=seats,resource_observers=True)
        score=g.score(focal,True)
        wins+=g.winner==focal
        unfinished+=g.winner is None
        vp+=score
        if g.winner is not None and g.winner!=focal:
            lost_vp+=score
    return name,[seed,wins,4,unfinished,vp,lost_vp]


def rank(mixed,strict,keys):
    result={}
    for k in keys:
        a,b=(paired([r[:5] for r in p[k]],[r[:5] for r in p["incumbent"]]) for p in (mixed,strict))
        ox,sx=(loser_points(p[k])-loser_points(p["incumbent"]) for p in (mixed,strict))
        w=.75*a["gain"]+.25*b["gain"]+.20*min(0.,b["gain"])
        final=w+CLOSE_LOSS_GAIN*(.75*ox+.25*sx)
        clean=not any(row[3] for p in (mixed,strict) for name in (k,"incumbent") for row in p[name])
        eligible=clean and a["gain"]>=.01 and b["gain"]>=-.045
        result[k]=dict(ordinary=a,strict=b,ordinary_loser_points_delta=ox,strict_loser_points_delta=sx,
                       win_only=w,augmented=final,eligible=eligible)
    return result


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7);a=ap.parse_args()
    docs=Path("docs");idx={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    live=(docs/idx[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong live incumbent")
    champ=json.loads(live);graph=(docs/idx["graph-imitation"]["path"]).read_bytes()
    pop=candidates(champ)
    meta=json.loads(json.dumps(dict(experiment="Terminal losing-point shaping versus win-only selection",
        incumbent=CONTROL,incumbent_config_sha256=PIN,incumbent_config=champ,profiles=pop,axes=AXES,
        panels=PANELS,loser_point_gain=CLOSE_LOSS_GAIN,exact_loser_points=True,ordinary_dice=True,
        focal_seats=4,six_orders=True,protected=["winning_offer","commit_finish","trade_defense"],
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        training_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        thresholds={"fit_ordinary":.01,"fit_strict":-.045,"screen":.015,
                    "mirror_lower":-.03,"strong":.02,"strong_lower":0})))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    if any(r.get(k)!=v for k,v in meta.items()):raise ValueError("Invalid checkpoint")
    if r.get("decision"):return
    raw=r.setdefault("raw",{})
    core.play=play
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),champ,graph)) as pool:
        def panel(k,choices):
            if k not in raw:
                s,n,m=PANELS[k]
                raw[k]=core.run(pool,list(choices.items()),s,n,m,k+"_partial",a.output,r)
                r[k]={j:{**scores([row[:5] for row in xs]),"loss_points":loser_points(xs)} for j,xs in raw[k].items()}
                save(a.output,r)
                print(k,{j:(v["wins"],round(v["loss_points"],3)) for j,v in r[k].items()},flush=True)
            return raw[k]
        choices={"incumbent":champ,**pop}
        f=panel("fit",choices);fs=panel("fit_strict",choices)
        ranks=r["fit_ranks"]=rank(f,fs,pop)
        top={metric:max(pop,key=lambda k:(ranks[k]["eligible"],ranks[k][metric],k))
             for metric in ("win_only","augmented")}
        r["fit_choices"]=top
        r["diagnostic_candidate"]=pop[top["augmented"]]
        frozen={k:pop[k] for k in sorted(set(top.values()))}
        choices={"incumbent":champ,**frozen}
        selected=r["selection_ranks"]=rank(panel("selection",choices),panel("selection_strict",choices),frozen)
        # Shaping never qualifies a lower-win contender. Fresh wins alone select
        # the finalist among the two locked fit choices.
        active=[k for k in frozen if ranks[k]["eligible"] and selected[k]["eligible"]]
        if not active:r["decision"]="reject: disjoint selection did not sustain raw win gains"
        else:
            name=max(active,key=lambda k:(selected[k]["win_only"],k));cfg=pop[name]
            r.update(selected=name,candidate=cfg,parameters=cfg["parameters"])
            def gate(k):
                s,n,_=PANELS[k]
                result=r[k]=core.describe({x:[row[:5] for row in xs] for x,xs in
                    panel(k,{"candidate":cfg,"incumbent":champ}).items()},s,n)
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


if __name__=="__main__":main()
