"""Fit paired quadratic policy interactions against a matched additive ablation."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from subprocess import check_output
import numpy as np

from antithetic_weights import AXES,config
from fit_dense_value import CONTROL,PIN
from planning_winning_offer import policy
from train_planning_v2 import paired,save,scores
import train_discard_horizon as core

PAIRS={"growth":("city-production","development"),"network":("road-capital","draft-portfolio")}
RADIUS=.225
SCHEDULE=dict(probe_mixed=(17847000,18,"strong"),probe_strict=(17848000,12,"conservative"),
              select_mixed=(17851000,60,"strong"),select_strict=(17852000,30,"conservative"),
              select_mirror=(17853000,30,"mirror"),screen=(17861000,108,"strong"),
              conservative=(17871000,108,"conservative"),mirror=(17881000,256,"mirror"),
              strong=(17891000,756,"strong"))
GRID=tuple(product((-1.,0.,1.),repeat=2))
WEIGHTS=(.75,.25)
DAMP=(.10,.10,.24,.24,.15)

def init(root,c,graph):
    core.policy=policy
    core.init(root,c,graph)

def name(pair,x,y):
    return "incumbent" if x==y==0 else f"{pair}:{int(x)}:{int(y)}"

def features(x,y):
    return (x,y,x*x,y*y,x*y)

def model(c,pair,x,y):
    keys=dict(zip(PAIRS[pair],(x*RADIUS,y*RADIUS)))
    ans=config(c,[keys.get(k,0.) for k in AXES])
    for k in ("trade_premium","trade_defense","counteroffer","commit_finish","winning_offer","monopoly"):
        assert ans[k]==c[k]
    assert ans["architecture"]==c["architecture"]
    return ans

def board_effects(rows,pair):
    old=np.array(rows["incumbent"],dtype=float)
    ans=[]
    for x,y in GRID:
        now=np.array(rows[name(pair,x,y)],dtype=float)
        assert np.array_equal(now[:,0],old[:,0]) and (now[:,2]==4).all() and not now[:,3].any()
        ans.append(((now[:,1]-old[:,1])+.020*(now[:,4]-old[:,4]))/4)
    return np.array(ans)

def surface(rows,pair):
    effects=[board_effects(rows[r],pair) for r in ("mixed","strict")]
    design=np.asarray([features(x,y) for x,y in GRID],dtype=float)
    def fit(data,with_interaction):
        d=design if with_interaction else design[:,:4]
        # Ridge shrinks uncertain curvature more than first-order effects.
        reg=np.diag(DAMP[:d.shape[1]])
        beta=np.linalg.solve(d.T@d+reg,d.T@data.mean(axis=1))
        return np.pad(beta,(0,5-len(beta)))
    mix=lambda terms:sum(w*a for w,a in zip(WEIGHTS,terms))
    full=mix([fit(x,True) for x in effects])
    additive=mix([fit(x,False) for x in effects])
    halves=[mix([fit(x[:,x.shape[1]//2:] if k else x[:,:x.shape[1]//2],True) for x in effects])[-1] for k in (0,1)]
    rng=np.random.default_rng(17847411)
    draws=np.array([mix([fit(a[:,rng.integers(0,a.shape[1],a.shape[1])],True) for a in effects])
                    for _ in range(450)])
    stdev=float(draws[:,-1].std(ddof=1))
    # Conservative shrinkage on the only added term; curvature terms shared.
    full[-1]*=full[-1]**2/(full[-1]**2+stdev**2+1e-8)
    def maximize(beta):
        opts=[(float(np.dot(features(x,y),beta)-.007*(x*x+y*y)),float(x),float(y))
              for x,y in product(np.linspace(-.8,.8,17),repeat=2)]
        value,x,y=max(opts,key=lambda t:(t[0],-t[1]**2-t[2]**2))
        return dict(point=[x,y],value=value)
    a,b=maximize(full),maximize(additive)
    gap=float(np.linalg.norm(np.asarray(a["point"])-np.asarray(b["point"])))
    benefit=float(np.dot(features(*a["point"]),full)-np.dot(features(*b["point"]),full))
    return dict(full=full.tolist(),additive=additive.tolist(),fold_interaction=halves,
                interaction_se=stdev,n_boards=[e.shape[1] for e in effects],full_step=a,additive_step=b,
                distance=gap,predicted_improvement=benefit)

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    raw=(a.pages/"models"/(CONTROL+".json")).read_bytes()
    assert sha256(raw).hexdigest()==PIN
    c=json.loads(raw)
    graph=(a.pages/{x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}["graph-imitation"]["path"]).read_bytes()
    meta=dict(experiment=158,objective="Local full-factorial opening/build interactions versus same-data additive model",
        incumbent=CONTROL,incumbent_config=c,incumbent_config_sha256=PIN,incumbent_architecture=c["architecture"],
        graph_sha256=sha256(graph).hexdigest(),simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
        pages_revision=check_output(["git","rev-parse","HEAD"],text=True).strip(),
        pages_tree=check_output(["git","rev-parse","HEAD:docs"],text=True).strip(),
        ruleset="classic-knight-preroll-v1",strong_opponents=[CONTROL,"graph-imitation","planning"],
        panels=SCHEDULE,pairs=PAIRS,radius=RADIUS,grid=GRID,parameters=c["parameters"])
    meta=json.loads(json.dumps(meta))
    r=json.loads(a.output.read_text()) if a.output.exists() else dict(meta)
    assert all(r.get(k)==v for k,v in meta.items())
    if r.get("decision"):return
    pop={name(k,x,y):model(c,k,x,y) for k in PAIRS for x,y in GRID if (x,y)!=(0,0)}
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        def sample(k,configs):
            key=k+"_raw"
            seed,n,mode=SCHEDULE[k]
            if key not in r:
                r[key]=core.run(pool,[*configs.items(),("incumbent",c)],seed,n,mode,k+"_partial",a.output,r)
                r[k]={h:scores(v) for h,v in r[key].items()}
                save(a.output,r)
                print(k,{h:v["wins"] for h,v in r[k].items()},flush=True)
            return r[key]
        first={m:sample("probe_"+m,pop) for m in ("mixed","strict")}
        fits={k:surface(first,k) for k in PAIRS}
        # Freeze the most useful fitted interaction, not the best observed grid model.
        best=max(fits,key=lambda k:(fits[k]["predicted_improvement"],fits[k]["full_step"]["value"]))
        diag=model(c,best,*fits[best]["full_step"]["point"])
        add=model(c,best,*fits[best]["additive_step"]["point"])
        f=fits[best]
        useful=(f["distance"]>=.15 and f["predicted_improvement"]>.0005 and f["full_step"]["value"]>0)
        r.update(surfaces=fits,selected_pair=best,interaction_distinguishable=useful,
                 diagnostic_candidate=diag,additive_candidate=add,candidate=None,population=pop)
        save(a.output,r)
        if not useful:r["decision"]="reject: interaction and additive optima not usefully distinct"
        else:
            q={}
            for m in ("mixed","strict","mirror"):
                ob=sample("select_"+m,{"interaction":diag,"additive":add})
                q[m]={h:paired(ob["interaction"],ob[h]) for h in ("incumbent","additive")}
            r["selection"]=q
            m,s,z=(q[k]["incumbent"]["gain"] for k in ("mixed","strict","mirror"))
            eligible=m>0 and s>=-.04 and z>=-.04 and .75*m+.25*s>0 and q["mixed"]["additive"]["gain"]>0
            if not eligible:r["decision"]="reject: interaction-aware profile missed untouched selection floors"
            else:
                r.update(candidate=diag,parameters=diag["parameters"])
                for k in ("screen","conservative","mirror","strong"):
                    rows=sample(k,{"candidate":diag})
                    seed,n,_=SCHEDULE[k]
                    r[k]=core.describe(rows,seed,n)
                    save(a.output,r)
                    d=r[k]["paired"];u=any(x["unfinished"] for x in r[k]["summary"].values())
                    if k=="screen":r["screen_failed"]=u or d["gain"]<.015
                    if k=="conservative" and r["screen_failed"]:
                        r["decision"]="reject: release screen";break
                    if k=="mirror" and (u or d["ci95"][0]<=-.03):
                        r["decision"]="reject: mirror";break
                    if k=="strong":r["decision"]="promote" if not u and d["gain"]>=.02 and d["ci95"][0]>0 else "reject: strong validation"
    save(a.output,r)
    print(r["decision"],flush=True)
if __name__=="__main__":main()
