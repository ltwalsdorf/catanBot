"""Rebuild an audited fit-only corpus and fit a common legal-move ranker."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

import numpy as np

from audit_coverage_first_rank import read
from collect_public_afterstate_menus import FEATURES,KINDS,state,stable
from collect_search_teacher import init
from fit_dense_value import CONTROL,PIN
from planning_certified_finish import initial
from simulator import Action
from train_coverage_first_rank import source,write_raw
from train_expert_disagreement import locked
from train_planning_v2 import save
from train_project_menu_rank import pay
import train_shared_afterstate_rank as prior

ARCHIVES=("319","324","325","326")
EXPECTED={
    "319-fit":"35c6eda66ede3829fa22d3ff7bf4e0a7c5d5b3902e03f69671b78931f17b2f2d",
    "324":"9e1f9f0583994ddfd3863cb79a305f77101663208665d5078426868ef999153a",
    "325-runner":"57a058e7e8efa964532eced04213ff0d76f56dbc7bcfeda27d7b604466c2ae92",
    "325-later":"f637d5e38b0de317a308fcef602b9eb4dd7f1f937b5723f1024f930d54d9cd9a",
    "326":"38ce2aa6e6173ddd16bc4ac6abf5835b25ba6f139efe811dfb9b8a7192ae51c9"}
KEYS=("seed","order","seat","strict")
MARGIN=.035
RIDGE=.35


def action_key(q):
    return (q[0],tuple(q[1]))


def identity(r):
    return (r["seed"],r["seat"],r["strict"],r["step"],tuple(action_key(j) for j in r["actions"]))


def merge(raw):
    by={}
    for q in raw:
        k=identity(q)
        if k not in by:
            by[k]=q
            continue
        prior=by[k]
        if any(q[f]!=prior[f] for f in (*KEYS,"turn","tapes","outcomes","archive")):
            raise ValueError("Duplicate contrast has conflicting exact replay outcomes")
        prior["origin"]=sorted(set(prior["origin"])|set(q["origin"]))
    return list(sorted(by.values(),key=identity))


def collect():
    raw=[]; meta={}; forbidden=set()
    for arch in ARCHIVES:
        d=Path("experiments/challengers")/arch
        r=json.loads((d/"paired.json").read_text())
        meta[arch]=r["meta"]
        if arch=="319":
            m,p=prior.load_manifest(Path("experiments/challengers/318/census.json"))
            forbidden.update(range(m["meta"]["seed"]+2000,m["meta"]["seed"]+2000+m["meta"]["boards"]))
            q=prior.select(p)["fit"]
            z=read(d/"paired.fit.json.gz",EXPECTED["319-fit"],True)
            for position,result in zip(q,z,strict=True):
                if any(result[j]!=position[j] for j in ("seed","seat","strict","menu_sha256")) or result["tapes"]!=position["tapes"][:prior.TAPES]:
                    raise ValueError("Ch319 fit lineage mismatch")
                state0=position["position"]
                acts=[v["move"] for v in state0["actions"]]
                for j,act in enumerate(acts[1:],1):
                    raw.append({k:position[k] for k in KEYS}|dict(archive=arch,origin=["fit"],step=state0["step"],
                        turn=state0["turn"],actions=[acts[0],act],tapes=result["tapes"],
                        outcomes=[[y[0],y[j]] for y in result["outcomes"]]))
            continue
        seed=r["meta"]["seed"]
        forbidden.update(range(seed+2000,seed+2000+r["meta"]["boards"]))
        reports=r["diagnostics"] if arch=="325" else {"fit":r}
        for path,fields in reports.items():
            key=f"{arch}-{path}" if arch=="325" else arch
            if fields["rollout_sha256" if arch=="325" else "rollouts_sha256"]!=EXPECTED[key]:
                raise ValueError("Historical artifact changed")
            filename=f"paired.{path}.rollouts.json.gz" if arch=="325" else "paired.rollouts.json.gz"
            for q in read(d/filename,EXPECTED[key],True)["fit"]:
                p=q["position"]
                if not seed<=q["seed"]<seed+r["meta"]["boards"]:
                    raise ValueError("Only original fit boards may enter the corpus")
                y=p["tails"]["incumbent"] if arch=="326" else p["rollouts"]
                raw.append({k:q[k] for k in KEYS}|dict(archive=arch,origin=[path],step=p["step"],
                           turn=p["turn"],actions=p["actions"],tapes=p["tapes"],outcomes=y))
    if any(r["seed"] in forbidden for r in raw):
        raise ValueError("Prior held boards are excluded")
    grouped={}
    for r in raw:
        prev=grouped.setdefault(r["seed"],r["archive"])
        if prev!=r["archive"]: raise ValueError("Archives must remain board-disjoint")
        if (len(r["outcomes"])!=len(r["tapes"]) or len(set(r["tapes"]))!=len(r["tapes"]) or
            any(len(y)!=2 or any(w not in (0,1) or turn<r["turn"] for w,turn in y) for y in r["outcomes"])):
            raise ValueError("Original matched terminals are incomplete")
    return merge(raw),meta,len(raw)


def features(bot,v,j,a,before):
    origin=initial(v)
    after=state(v,origin if j.kind=="end" else pay(v,origin,j),j.kind=="buy")
    x=[v.turn/100,max(q for s,q in enumerate(v.scores) if s!=v.seat)/10,
       sum(q for s,q in enumerate(v.hand_sizes) if s!=v.seat)/30,
       *before,*(y-x for x,y in zip(before,after,strict=True)),
       *(int(j.kind!="end" and x==0 and y==1) for x,y in zip(before[-4:],after[-4:],strict=True)),
       *(int(j.kind==k) for k in ("city","settlement","road","buy")),
       *(int(j.kind==k) for k in KINDS),(bot.score(v,j)-bot.score(v,a))/10]
    if len(x)!=len(FEATURES):
        raise ValueError("Economic feature schema changed")
    return {"move":[j.kind,list(j.args)],"x":x}


def replay_task(rows):
    sim=source(*(rows[0][k] for k in KEYS))
    by={}
    for r in rows: by.setdefault(r["step"],[]).append(r)
    out=[]
    for step in range(max(by)+1):
        bot,v=sim.decision()
        prev=locked(bot)
        a=bot.choose(v)
        if step in by:
            for r in by[step]:
                actions=[Action(*action_key(x)) for x in r["actions"]]
                if (v.seat!=r["seat"] or v.turn!=r["turn"] or v.phase!="main" or v.offer is not None or
                    prev or locked(bot) or actions[0]!=a or any(j.kind not in KINDS for j in actions)):
                    raise ValueError(f"Source action or protected state did not replay: {r['archive']}/{r['seed']}/{step}")
                for j in actions: sim.game.validate(j)
                before=state(v,initial(v))
                out.append({**r,"menu":[features(bot,v,j,a,before) for j in actions]})
        if step<max(by): sim.advance(a)
    return out


def replay_jobs(rows):
    groups={}
    for r in rows: groups.setdefault(tuple(r[k] for k in KEYS),[]).append(r)
    return list(groups.values())


def fit(rows,context):
    x=np.asarray([prior.vector(r["menu"][1],r["menu"][0],context) for r in rows])
    y=np.asarray([np.mean([b[0]-a[0] for a,b in r["outcomes"]]) for r in rows])
    menus=Counter((r["seed"],r["seat"],r["strict"],r["step"]) for r in rows)
    w=np.asarray([1/menus[(r["seed"],r["seat"],r["strict"],r["step"])] for r in rows])
    strata=Counter()
    for r,q in zip(rows,w,strict=True): strata[(r["archive"],r["strict"])]+=q
    w/=np.asarray([strata[(r["archive"],r["strict"])] for r in rows])
    scale=np.maximum(.08,np.sqrt(np.average(x*x,axis=0,weights=w)))
    z=x/scale
    wgt=np.linalg.solve((z*w[:,None]).T@z/w.sum()+RIDGE*np.eye(z.shape[1]),z.T@(w*y)/w.sum())
    return dict(context=context,weights=wgt.tolist(),scale=scale.tolist(),ridge=RIDGE,margin=MARGIN,
                archives=sorted({r["archive"] for r in rows}),rows=len(rows))


def evaluate(rows,m):
    y=np.asarray([np.mean([b[0]-a[0] for a,b in r["outcomes"]]) for r in rows])
    x=np.asarray([prior.vector(r["menu"][1],r["menu"][0],m["context"]) for r in rows])
    pred=(x/np.asarray(m["scale"]))@np.asarray(m["weights"])
    use=pred>=MARGIN
    return dict(samples=len(rows),changes=int(use.sum()),mse=float(np.mean((y-pred)**2)),
                anchor_mse=float(np.mean(y*y)),mean_paired_net=float(np.mean(y*use)))


def diagnostics(rows):
    r={}
    for archive in ARCHIVES:
        f=[q for q in rows if q["archive"]!=archive]
        h=[q for q in rows if q["archive"]==archive]
        if {q["seed"] for q in f}&{q["seed"] for q in h}:
            raise ValueError("Cross-archive board leakage")
        r[archive]={k:{tag:evaluate([q for q in h if q["strict"]==b],m) for tag,b in (("ordinary",False),("strict",True))}
                    for k,v in (("compact",False),("context",True)) if (m:=fit(f,v))}
    return r


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    raw,meta,n=collect()
    docs=Path("docs")
    cat={q["id"]:q for q in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (CONTROL,"graph-imitation")]
    sim=sha256(Path("simulator.py").read_bytes()).hexdigest()
    if sha256(champ).hexdigest()!=PIN or any(m.get("champion_sha256",PIN)!=PIN or
        m.get("graph_sha256",sha256(graph).hexdigest())!=sha256(graph).hexdigest() or
        m.get("simulator_sha256",sim)!=sim for m in meta.values()):
        raise ValueError("Historical policies or simulator incompatible")
    corpus=[]
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        for result in pool.map(replay_task,replay_jobs(raw)): corpus.extend(result)
    corpus.sort(key=identity)
    if len(corpus)!=len(raw): raise ValueError("Missing replays")
    c=write_raw(a.output.with_suffix(".corpus.json.gz"),corpus)
    model={k:fit(corpus,v) for k,v in (("compact",False),("context",True))}
    mp=a.output.with_suffix(".model.json")
    save(mp,model)
    save(a.output,dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),sources=EXPECTED,
        features=FEATURES,corpus_sha256=c,model_sha256=sha256(mp.read_bytes()).hexdigest(),
        raw_rows=n,deduplicated_rows=len(corpus),by_archive=dict(Counter(r["archive"] for r in corpus)),
        leave_archive_out=diagnostics(corpus),fresh_validation=False))
    print("auditable pooled fit",n,"to",len(corpus),flush=True)


if __name__=="__main__":
    main()
