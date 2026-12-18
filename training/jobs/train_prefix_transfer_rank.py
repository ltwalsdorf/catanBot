"""Fit legal move effects from different live opening trajectories, with a held prefix."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from collect_public_afterstate_menus import menu,stable
from collect_search_teacher import init
from fit_dense_value import CONTROL,PIN
from planning_first_port_road import first_road,options
from planning_winning_offer import policy
from simulator import Action
import train_discard_horizon as core
from train_coverage_first_rank import source,write_raw
from train_distinct_turn_plans import memory
from train_expert_disagreement import branch,locked
from train_planning_v2 import save
from train_shared_afterstate_rank import fit,choose
from train_warm_policy import compatible,switch

OLD_ID="planning-winning-offer-55"
OLD=None
TAPES=4
CAP={"fit":12,"hold":8}
MIN_TURN=12
MAX_TURN=48


def initialize(root,champion,graph,previous):
    global OLD
    init(root,champion,graph)
    if not compatible(champion,previous):
        raise ValueError("Opening policies have incompatible non-weight settings")
    OLD=previous


def create(job):
    seed,order,seat,strict,prefix=job
    sim=source(seed,order,seat,strict)
    target=None
    if prefix=="previous":
        target=policy(seed*4+seat,seat,core._INCUMBENT)
        # Change weights in place before play. Same observers, policy class,
        # seeded tie-break state and trade logic; only the weight prefix differs.
        switch(sim.bots[seat],policy(seed*4+seat,seat,OLD))
    return sim,target


def choose_before(sim,target,job):
    seed,_,seat,_,prefix=job
    b,v=sim.decision()
    if target is not None and v.seat==seat and v.phase=="roll" and v.turn>=MIN_TURN and not locked(b):
        switch(b,target)
        target=None
    guard=locked(b)
    a=b.choose(v)
    edited=False
    if (prefix=="outward" and v.seat==seat and first_road(v) and not guard and not locked(b)):
        offers=[(options(v,x.args[0],True)[0],x) for x in v.actions if x.kind=="road"]
        baseline=next(j for j,x in offers if x==a)
        best=max(offers,key=lambda z:(z[0],stable(seed,seat,z[1].args)))
        if best[0]>baseline:
            a=best[1]
            edited=True
    return b,v,a,guard,target,edited


def state_key(v):
    return stable(v.turn,v.buildings,v.roads,v.hand,v.bank,v.scores,v.robber,v.seat)


def capture(b,v,a,i,key):
    p=menu(b,v,a,i)
    if not p:
        return None
    return dict(step=i,menu_hash=stable(p),state_key=state_key(v),token=stable(key,i),band=p["band"])


def census(job):
    sim,target=create(job)
    edited=False
    candidates=[]
    for i in range(10000):
        if sim.game.winner is not None or sim.game.turn>MAX_TURN:
            return dict(job=job,edited=edited,candidates=candidates)
        b,v,a,guard,target,e=choose_before(sim,target,job)
        edited|=e
        active=(job[-1]!="outward" or edited)
        if active and target is None and v.seat==job[2] and v.turn>=MIN_TURN and not guard and not locked(b):
            q=capture(b,v,a,i,job)
            if q:
                candidates.append(q)
        sim.advance(a)
    raise RuntimeError("Unfinished source prefix")


def deduplicate(rows):
    """Remove alternate-prefix positions also reached by the matched incumbent."""
    base={tuple(r["job"][:4]):{q["state_key"] for q in r["candidates"]}
          for r in rows if r["job"][-1]=="incumbent"}
    compact=[]
    for r in rows:
        menus={}
        discarded=0
        for q in r["candidates"]:
            if r["job"][-1]!="incumbent" and q["state_key"] in base[tuple(r["job"][:4])]:
                discarded+=1
                continue
            band=q["band"]
            if band not in menus or q["token"]<menus[band]["token"]:
                menus[band]=q
        compact.append(dict(job=r["job"],edited=r["edited"],menus=menus,
                            duplicate_incumbent_states=discarded,candidates=len(r["candidates"])))
    return compact


def pick(rows,cap):
    groups={}
    used=set()
    count={}
    for band in ("5-7","3-4"):
        for strict in (False,True):
            prefixes=sorted({r["job"][-1] for r in rows})
            for prefix in prefixes:
                key=f"{prefix}:{strict}:{band}"
                pool=[r for r in rows if r["job"][-1]==prefix and r["job"][3]==strict and band in r["menus"]]
                count[key]=len(pool)
                picks=[]
                for _ in range(cap):
                    pool2=[r for r in pool if tuple(r["job"]) not in used]
                    if not pool2:
                        break
                    r=min(pool2,key=lambda r:(sum(x["job"][0]==r["job"][0] for x in picks),
                          sum(x["job"][2]==r["job"][2] for x in picks),r["menus"][band]["token"]))
                    picks.append(dict(job=r["job"],**r["menus"][band]))
                    used.add(tuple(r["job"]))
                groups[key]=picks
    return groups,count


def replay(r):
    job=r["job"]
    sim,target=create(job)
    changed=False
    for i in range(r["step"]+1):
        b,v,a,guard,target,e=choose_before(sim,target,job)
        changed|=e
        if i<r["step"]:
            sim.advance(a)
    p=menu(b,v,a,i)
    if (target is not None or b.policy!=policy(0,v.seat,core._INCUMBENT).policy
        or (job[-1]=="outward" and not changed)
        or guard or locked(b) or not p or stable(p)!=r["menu_hash"] or state_key(v)!=r["state_key"]):
        raise ValueError("Bad replay or non-incumbent continuation")
    return sim,p


def label(work):
    r,models=work
    sim,p=replay(r)
    acts=[Action(k,tuple(v)) for k,v in (x["move"] for x in p["actions"])]
    for a in acts:
        sim.game.validate(a)
    keys=[int(stable("prefix-transfer-v1",r["job"],r["step"],i)[:15],16) for i in range(TAPES)]
    memo=memory(sim)
    picks={k:choose({"position":p},m) for k,m in models.items()}
    ids=sorted({0,*picks.values()}) if models else list(range(len(acts)))
    return dict(row=r,position=p,tapes=keys,indices=ids,picks=picks,
                outcomes=[[branch(sim,memo,acts[i],k,r["job"][2]) for i in ids] for k in keys])


def build(rows):
    # Equal numbers of training menus: control uses every incumbent prefix
    # menu and mixed uses half of each bucket from both sources.
    groups={}
    for r in rows:
        prefix=r["row"]["job"][-1]
        bucket=(r["row"]["job"][3],r["row"]["band"])
        groups.setdefault((prefix,*bucket),[]).append(r)
    control=[]
    mixed=[]
    for strict in (False,True):
        for band in ("3-4","5-7"):
            same,old=[sorted(groups[(k,strict,band)],key=lambda r:r["row"]["token"])
                      for k in ("incumbent","previous")]
            half=min(len(same),len(old))//2
            control.extend(same[:2*half])
            mixed.extend(same[:half]+old[:half])
    def head(p):
        return fit(p,p,True)
    return dict(control=head(control),mixed=head(mixed))


def outcomes(rows):
    out={}
    for r in rows:
        j=r["row"]["job"]
        k=f"{j[-1]}:{j[3]}"
        p=out.setdefault(k,dict(n=0,incumbent=0,control=0,mixed=0,control_edits=0,mixed_edits=0))
        p["n"]+=len(r["tapes"])
        p["incumbent"]+=sum(x[0][0] for x in r["outcomes"])
        for name,i in r["picks"].items():
            p[name]+=sum(x[r["indices"].index(i)][0] for x in r["outcomes"])
            p[name+"_edits"]+=int(i!=0)
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=35147000)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    docs=Path("docs")
    cat={o["id"]:o for o in json.loads((docs/"bots.json").read_text())}
    champ=(docs/cat[CONTROL]["path"]).read_bytes()
    old=(docs/cat[OLD_ID]["path"]).read_bytes()
    graph=(docs/cat["graph-imitation"]["path"]).read_bytes()
    if sha256(champ).hexdigest()!=PIN:
        raise ValueError("Wrong incumbent")
    jobs={f:[(a.seed+d+i,i%6,s,t,k) for i in range(24) for s in range(4) for t in (False,True) for k in prefixes]
          for f,d,prefixes in (("fit",0,("incumbent","previous")),("hold",2000,("incumbent","outward")))}
    meta=dict(seed=a.seed,base=check_output(["git","rev-parse","HEAD"],text=True).strip(),champion=PIN,
              previous=sha256(old).hexdigest(),graph=sha256(graph).hexdigest(),source=sha256(Path(__file__).read_bytes()).hexdigest(),
              simulator=sha256(Path("simulator.py").read_bytes()).hexdigest(),tapes=TAPES,min_turn=MIN_TURN,max_turn=MAX_TURN,
              schedule_sha256=stable(jobs))
    hashes={}
    census_rows={}
    counts={}
    rows={}
    labels={}
    models={}
    with ProcessPoolExecutor(a.workers,initializer=initialize,initargs=(str(docs/"runtime"),json.loads(champ),graph,json.loads(old))) as pool:
        for k,items in jobs.items():
            census_rows[k]=[]
            for i,r in enumerate(pool.map(census,items,chunksize=2),1):
                census_rows[k].append(r)
                if i%48==0:
                    print(k,"census",i,len(items),flush=True)
            census_rows[k]=deduplicate(census_rows[k])
            rows[k],counts[k]=pick(census_rows[k],CAP[k])
        for k,d in (("census",census_rows),("plan",rows)):
            hashes[k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),d)
        planned={k:{s:len(v) for s,v in groups.items()} for k,groups in rows.items()}
        supported=all(n>=6 for g in planned.values() for n in g.values())
        print("plan",planned,supported,flush=True)
        if supported:
            for k in ("fit","hold"):
                labels[k]=[]
                work=[(r,models) for g in rows[k].values() for r in g]
                for i,z in enumerate(pool.map(label,work),1):
                    labels[k].append(z)
                    if i%16==0:
                        print(k,"labels",i,len(work),flush=True)
                hashes[k]=write_raw(a.output.with_suffix(f".{k}.json.gz"),labels[k])
                if k=="fit":
                    models=build(labels[k])
                    p=a.output.with_suffix(".model.json")
                    save(p,models)
                    hashes["model"]=sha256(p.read_bytes()).hexdigest()
                    print("frozen",hashes["model"],flush=True)
    held=outcomes(labels.get("hold",[]))
    branches=sum(len(x) for data in labels.values() for r in data for x in r["outcomes"])
    q=dict(meta=meta,hashes=hashes,counts=counts,planned=planned,held=held,branches=branches,supported=supported,
           outward_changes=sum(r["edited"] for r in census_rows["hold"]),
           duplicate_incumbent_states={k:sum(r["duplicate_incumbent_states"] for r in group)
                                        for k,group in census_rows.items()},
           diagnostic_pass=supported and all(v["mixed_edits"]>=4 and v["mixed"]>max(v["control"],v["incumbent"])
                                            for v in held.values()))
    save(a.output,q)
    print(json.dumps(q),flush=True)


if __name__=="__main__":
    main()
