"""Fit a stack of frozen phase-local specialists, then compare on disjoint boards."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from itertools import product
import gzip,json
from math import exp
from pathlib import Path
from subprocess import check_output

from fit_dense_value import CONTROL,PIN
from planning_phase_recombine import ARCH,HEADS,policy,settings
import train_discard_horizon as core
from train_planning_v2 import paired,save,scores

BAND=28747000
PANELS={"fit":(BAND,36,"strong"),"fit_strict":(BAND+1000,24,"conservative"),
        "selection":(BAND+2000,60,"strong"),"selection_strict":(BAND+3000,30,"conservative"),
        "screen":(BAND+4000,108,"strong"),"conservative":(BAND+5000,48,"conservative"),
        "mirror":(BAND+6000,256,"mirror"),"strong":(BAND+7000,756,"strong")}
SOURCES=(
    "experiments/challengers/267/challenger-267-piece-liquidity.json",
    "experiments/challengers/265/challenger-265-opening-flex.json",
    "experiments/challengers/264/challenger-264-discard-route.json",
)

def extract():
    params={}
    hashes={}
    for head,file in zip(HEADS,SOURCES):
        data=Path(file).read_bytes()
        r=json.loads(data)
        if r["incumbent_config_sha256"]!=PIN or not r["decision"].startswith("reject"):
            raise ValueError("Unexpected source experiment")
        params[head]=(r.get("candidate") or r["diagnostic_candidate"])[head]
        hashes[file]=sha256(data).hexdigest()
    return params,hashes


def init(root,champ,graph):
    core.policy=policy
    core.init(root,champ,graph)


def candidates(champ):
    inherited,_=extract()
    answer={}
    for bits in product("01",repeat=3):
        code="".join(bits)
        if code=="000":continue
        cfg={**deepcopy(champ),"architecture":ARCH,
             "phase_recombine":{**deepcopy(inherited),"which":code}}
        settings(cfg["phase_recombine"])
        answer[code]=cfg
    return answer


def rank(mixed,strict,pop):
    ans={}
    for k in pop:
        a=paired(mixed[k],mixed["incumbent"]);b=paired(strict[k],strict["incumbent"])
        # Both halves receive all six opponent permutations: slice in groups of six
        # below instead of by seat parity for the actual stability check.
        indices=[[j for j in range(len(mixed[k])) if j//6%2==i] for i in range(2)]
        x,y=[paired([mixed[k][j] for j in ix],[mixed["incumbent"][j] for j in ix])["gain"] for ix in indices]
        clean=not any(scores(rows[name])["unfinished"] for rows in (mixed,strict) for name in (k,"incumbent"))
        ans[k]=dict(ordinary=a,strict=b,ordinary_subblocks=(x,y),
                    fitness=.68*a["gain"]+.22*b["gain"]+.10*min(x,y),
                    eligible=clean and a["gain"]>=.01 and b["gain"]>=-.05 and min(x,y)>=-.025)
    return ans


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7);a=p.parse_args()
    docs=Path("docs");idx={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    live=(docs/idx[CONTROL]["path"]).read_bytes()
    if sha256(live).hexdigest()!=PIN:raise ValueError("Wrong live incumbent")
    champ=json.loads(live);graph=(docs/idx["graph-imitation"]["path"]).read_bytes()
    pop=candidates(champ)
    meta=json.loads(json.dumps(dict(experiment="Frozen paid-build, return-placement, and discard specialist recombination",
        incumbent=CONTROL,incumbent_config_sha256=PIN,incumbent_config=champ,
        profiles=pop,sources=extract()[1],heads=HEADS,panels=PANELS,protected=["winning_offer","commit_finish","trade_defense"],
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        thresholds={"over_best_single":.005,"fit_ordinary":.01,"worst_ordinary_fit_block":-.025,"fit_strict":-.05,
        "screen":.015,"mirror_lower":-.03,"strong":.02,"strong_lower":0})))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    if any(r.get(k)!=v for k,v in meta.items()):raise ValueError("Invalid checkpoint")
    if r.get("decision"):return
    raw=r.setdefault("raw",{})
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),champ,graph)) as pool:
        def panel(k,choices):
            if k not in raw:
                s,n,m=PANELS[k]
                raw[k]=core.run(pool,list(choices.items()),s,n,m,k+"_partial",a.output,r)
                r[k]={j:scores(xs) for j,xs in raw[k].items()}
                save(a.output,r)
                print(k,{j:v["wins"] for j,v in r[k].items()},flush=True)
            return raw[k]
        choices={"incumbent":champ,**pop}
        ranking=r["fit_ranks"]=rank(panel("fit",choices),panel("fit_strict",choices),pop)
        order=sorted(ranking,key=lambda k:(-ranking[k]["fitness"],k))
        r["diagnostic_candidate"]=pop[order[0]]
        best_single=max((k for k in pop if k.count("1")==1),key=lambda k:(ranking[k]["fitness"],k))
        keep=[]
        for k in order:
            if ranking[k]["eligible"] and k.count("1")>1 and paired(raw["fit"][k],raw["fit"][best_single])["gain"]>=.005:
                keep.append(k)
        keep=keep[:2]
        r["fit_best_single"]=best_single
        if keep:keep.append(best_single)
        if not keep:r["decision"]="reject: no stable fit profile"
        else:
            choices={"incumbent":champ,**{k:pop[k] for k in keep}}
            selected=r["selection_ranks"]=rank(panel("selection",choices),panel("selection_strict",choices),keep)
            active=[k for k in keep if k.count("1")>1 and selected[k]["eligible"] and paired(raw["selection"][k], raw["selection"][best_single])["gain"]>=.005]
            if not active:r["decision"]="reject: disjoint selection"
            else:
                name=max(active,key=lambda k:(selected[k]["fitness"],k))
                cfg=pop[name]
                r.update(selected=name,candidate=cfg,parameters=cfg["parameters"])
                def gate(k):
                    s,n,_=PANELS[k]
                    result=r[k]=core.describe(panel(k,{"candidate":cfg,"incumbent":champ}),s,n)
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
