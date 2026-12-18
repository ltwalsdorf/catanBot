"""Compare recent pooled fit-only economic labels with a single-archive ranker."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output
from gzip import decompress

import numpy as np

from collect_future_world_teacher import sampled_future
from collect_search_teacher import init
from diagnose_dice_variance import dice
from fit_dense_value import CONTROL,PIN
from simulator import Action
import train_coverage_first_rank as core
from train_distinct_turn_plans import memory
from train_expert_disagreement import RIDGE,locked,predict
from train_planning_v2 import save

ARMS=("single","pooled","balanced")
DIRS=("bank>end","buy>end")
PINNED={349: ('2b31b1684db88f598c963554ee1419807b643da5d12fef9d65313330f1b926bc', '90c3eb07ad4c0169fa10bf624f3ac1136eb4ad029d2b52f6655df2dfbc3d6b45', 'f6c3b96e81a4712a96254a1cdd4e99517d27af5589179ed854496fb9de270d75', '36e54c5ea59fd3237326ed634b6d66ad14cf1abadc9e5a3f6f54c7b00b6bb9ac'), 350: ('33200af649cbcfdd3f0e87b729adb7c479907378f3e0141659404413f9a6d6df', '608dfe950cf995bbc09ad2f3ebf6d19470f62a5687322adf462a4909e6e1f301', '5abdea1cb3b0f8df9df20a9c188074de238500945637d2e2829306b9db0d262a', '43e8c94284ab2d352df392fa52cc10952da40c432600d3e7f6527b979a92e44a'), 351: ('343901bafadd9b74c73f014e0e791361e452a50368b91707e634a016db89dfd5', 'a6fc2a0311b4a68e347dcffeb09fb7a059e5815aaa689cd62c01e74f054cb493', '10ef2ddaefa93f28c357033ca748bc030a43397f493692294288e9f6538861eb', '26d79880ec4f83919b71ac30f02fcac5491759c2bed8a1f4488499e7c05204aa'), 352: ('0472d9c2751d2f17a054db8994c5b965516ab9c6717f942b52dbc57c1a2789d4', 'c3fefbca72989b75c920d8b9fe70abddd89010e2f0b7ce9bc6d93c3b43deb0f4', '4719427bab4652cadd0f856c05475d8994985f7302e59d9a2ef84992204e2878', 'ab64aa73a50ea7a7c1b8c8602eaf47d6508eb897d9926cd41912eeeb1b63396d'), 353: ('97d43e6c0b982e6da99984bf4c58766a3ce090f7915c298d1f86349addebde35', '801f8b2a31f931f890472683787f9807e767b11263635da7ad6cb91d90cf1d22', 'e18d39d824fe38ee3ae1411311aae5bf6b8a00bf23a17cedf9f6857e3ca500a0', '7709a1be51c9c52c63ad30fec995ef3851a7dce3b691a0b1e5e6868369bb75d1')}
SOURCES={349: 'crossed_trade_future', 350: 'public_friction', 351: 'stratified_first_roll', 352: 'event_coupled', 353: 'adaptive_rollout'}
FEATURE_SOURCE="8aa811201bf5d8edce1be4c71e2aca0ff2523e25843172e11146025a4b74c03b"
TRAIN_TAPES=4
KINDS=core.KINDS
CAP=18
FLOOR=14
TAPES=8
MARGIN=.035


census_job=core.census_job


def read(path,digest,gzip=False):
    raw=Path(path).read_bytes()
    if sha256(raw).hexdigest()!=digest:
        raise ValueError(f"Archive checksum: {path}")
    return json.loads(decompress(raw) if gzip else raw)


def corpus(sim_hash,graph_hash):
    used=set()
    archive_boards=set()
    all_rows=[]
    for k,hashes in PINNED.items():
        root=Path(f"experiments/challengers/{k}/paired")
        report=read(root.with_suffix(".json"),hashes[0])
        plan=read(root.with_suffix(".plan.json.gz"),hashes[1],True)
        raw=read(root.with_suffix(".rollouts.json.gz"),hashes[2],True)["fit"]
        source=Path(f"training/jobs/train_{SOURCES[k]}_rank.py").read_bytes()
        m=report["meta"]
        if (sha256(source).hexdigest()!=hashes[3] or m["source_sha256"]!=hashes[3]
            or m["champion_sha256"]!=PIN or m["graph_sha256"]!=graph_hash or m["simulator_sha256"]!=sim_hash
            or report["plan_sha256"]!=hashes[1] or report["rollouts_sha256"]!=hashes[2]):
            raise ValueError("Archive does not match common source")
        fitset=set(range(m["seed"],m["seed"]+m["boards"]))
        holdset=set(range(m["seed"]+2000,m["seed"]+2000+m["boards"]))
        if archive_boards&(fitset|holdset) or fitset&holdset:
            raise ValueError("Training and held board bands overlap")
        archive_boards|=fitset|holdset
        for q,r in zip(plan["fit"],raw,strict=True):
            p=r["position"]
            expected={**{j:u for j,u in r.items() if j!="adaptive_n"},
                      "position":{j:u for j,u in p.items() if j not in ("tapes","tails","outcomes")}}
            ident=(r["seed"],r["seat"],r["strict"])
            if (expected!=q or ident in used or r["seed"] not in fitset or not p["x"]
                    or ">".join(a[0] for a in p["actions"])!=r["direction"]):
                raise ValueError("Non-fit or mismatched menu")
            used.add(ident)
            if r["direction"] not in DIRS:
                continue
            if k in (349,350):
                y=p["tails"]["strict" if r["strict"] else "ordinary"]
            elif k in (351,352):
                y=p["outcomes"]["iid" if k==351 else "legacy"]
            else:
                y=p["outcomes"]
            pairs=[[a[0],b[0]] for a,b in y[:TRAIN_TAPES]]
            if len(pairs)!=TRAIN_TAPES or any(a not in (0,1) or b not in (0,1) for a,b in pairs):
                raise ValueError("Incomplete terminal labels")
            all_rows.append(dict(archive=k,seed=r["seed"],seat=r["seat"],strict=r["strict"],
                                 direction=r["direction"],x=p["x"],pairs=pairs))
    if len({len(q["x"]) for q in all_rows})!=1:
        raise ValueError("Mixed feature schemas")
    return all_rows,archive_boards


def schedule(census):
    groups=core.rows_by_direction(census)
    used=set()
    picks=[]
    for d in DIRS:
        for strict in (False,True):
            rows=sorted(groups.get(d,{}).get(strict,[]),key=lambda r:sha256(
                f"{d}/{r['seed']}/{r['seat']}/{strict}".encode()).digest())
            board=Counter()
            seat=Counter()
            order=Counter()
            n=0
            while n<CAP and rows:
                r=min(rows,key=lambda z:(board[z["seed"]],seat[z["seat"]],order[z["order"]]))
                rows.remove(r)
                ident=(r["seed"],r["seat"],r["strict"])
                if ident in used:
                    continue
                used.add(ident)
                picks.append(r)
                board[r["seed"]]+=1
                seat[r["seat"]]+=1
                order[r["order"]]+=1
                n+=1
            if n<FLOOR or len(board)<FLOOR//2:
                return core.count(groups),[]
    return core.count(groups),picks


def branch(sim,a,key,seat):
    s=deepcopy(sim,memory(sim))
    g=s.game
    s.game.dice=dice(key^0x326D59)
    sampled_future(g,key^0x326D3A)
    g.validate(a)
    s.advance(a)
    for _ in range(20000):
        if g.winner is not None:
            return [int(g.winner==seat),g.turn]
        b,v=s.decision()
        move=b.choose(v)
        s.advance(move)
    raise ValueError("Unfinished continuation")


def labels(job):
    r=job
    sim=core.source(*(r[k] for k in ("seed","order","seat","strict")))
    p=r["position"]
    for i in range(p["step"]+1):
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if i<p["step"]:
            sim.advance(a)
    q=core.capture(bot,v,a,{},i)
    if v.seat!=r["seat"] or prior or locked(bot) or p!=q.get(r["direction"]):
        raise ValueError("Exact source prefix did not replay")
    k,args=p["actions"][1]
    b=Action(k,tuple(args))
    base=(((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i)*32
    keys=list(range(base+16,base+16+TAPES))
    outcomes=[[branch(sim,j,t,r["seat"]) for j in (a,b)] for t in keys]
    return {**r,"position":{**p,"tapes":keys,"outcomes":outcomes}}


def fit(data,key):
    rows=[r for r in data if key!="single" or r["archive"]==353]
    cells=Counter((r["direction"],r["strict"]) for r in rows)
    if len(cells)!=4:
        raise ValueError("Unmatched training cells")
    weight=np.asarray([1/cells[r["direction"],r["strict"]] if key=="balanced" else 1. for r in rows])
    weight/=weight.sum()
    x=np.asarray([r["x"] for r in rows])
    center=weight@x
    scale=np.maximum(np.sqrt(weight@((x-center)**2)),.10)
    z=np.column_stack((np.ones(len(x)),(x-center)/scale))
    y=np.asarray([np.mean([b-a for a,b in r["pairs"]]) for r in rows])
    reg=np.diag([RIDGE/4]+[RIDGE]*x.shape[1])
    w=np.linalg.solve(z.T@(weight[:,None]*z)+reg,z.T@(weight*y))
    return dict(center=center.tolist(),scale=scale.tolist(),weights=w.tolist(),fit_positions=len(x))


def metrics(rows,models):
    results={}
    for r in rows:
        p=r["position"]
        prefix=str(r["strict"]).lower()
        cell=results.setdefault(prefix,dict(n=0,edits=Counter(),wins=Counter(),halves=[Counter(),Counter()],
                                            by_direction={}))
        use={k:int(predict(models[k],p["x"])>=MARGIN) for k in ARMS}
        cell["edits"].update(use)
        cell["edits"]["disagree"]+=use["single"]!=use["pooled"]
        d=cell["by_direction"].setdefault(r["direction"],Counter())
        for i,pair in enumerate(p["outcomes"]):
            cell["n"]+=1
            for name,j in (dict(anchor=0,always=1)|use).items():
                cell["wins"][name]+=pair[j][0]
                cell["halves"][i//4][name]+=pair[j][0]
                d[name]+=pair[j][0]
    return results


def ready(r):
    return all(g["edits"]["pooled"]>=6 and g["edits"]["disagree"]>=4 and
               g["wins"]["pooled"]>max(g["wins"][k] for k in ("anchor","single")) and
               all(h["pooled"]>=h["anchor"] for h in g["halves"])
               for g in r.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=37347000)
    p.add_argument("--boards",type=int,default=84)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<1000 or a.boards%6:
        p.error("Use complete order blocks")
    docs=Path("docs")
    cat={j["id"]:j for j in json.loads((docs/"bots.json").read_text())}
    champ,graph=[(docs/cat[k]["path"]).read_bytes() for k in (CONTROL,"graph-imitation")]
    if sha256(champ).hexdigest()!=PIN or sha256(Path(core.__file__).read_bytes()).hexdigest()!=FEATURE_SOURCE:
        raise ValueError("Champion or feature source changed")
    meta=dict(seed=a.seed,boards=a.boards,tapes=TAPES,fit_tapes=TRAIN_TAPES,
              champion_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),
              simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
              base=check_output(["git","rev-parse","HEAD"],text=True).strip())
    data,boards=corpus(meta["simulator_sha256"],meta["graph_sha256"])
    if boards.intersection(range(a.seed,a.seed+a.boards)):
        raise ValueError("Fresh boards overlap an archive")
    model={k:fit(data,k) for k in ARMS}
    mp=a.output.with_suffix(".model.json")
    save(mp,model)
    r=dict(meta=meta,model_sha256=sha256(mp.read_bytes()).hexdigest(),
           corpus_sha256=core.write_raw(a.output.with_suffix(".corpus.json.gz"),data),
           fit_archives=dict(Counter(q["archive"] for q in data)),diagnostic_pass=False)
    print("models frozen",r["fit_archives"],flush=True)
    with ProcessPoolExecutor(a.workers,initializer=init,initargs=(str(docs/"runtime"),json.loads(champ),graph)) as pool:
        jobs=[(a.seed+i,i%6,j,b) for i in range(a.boards) for b in (False,True) for j in range(4)]
        census=list(pool.map(census_job,jobs))
        gate,chosen=schedule(census)
        r.update(gate=gate,census_sha256=core.write_raw(a.output.with_suffix(".census.json.gz"),census),
                 plan_sha256=core.write_raw(a.output.with_suffix(".plan.json.gz"),chosen),labelled=bool(chosen))
        print("frozen plan",len(chosen),flush=True)
        if chosen:
            z=list(pool.map(labels,chosen))
            r.update(hold=metrics(z,model),rollouts_sha256=core.write_raw(a.output.with_suffix(".rollouts.json.gz"),z))
            r["diagnostic_pass"]=ready(r["hold"])
    save(a.output,r)
    print("done",r["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
