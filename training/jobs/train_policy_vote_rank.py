"""Does exact agreement between two published teachers improve economic move selection?"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from subprocess import check_output

from fit_dense_value import CONTROL, PIN
from planning_certified_finish import initial
from simulator import Action
from train_expert_disagreement import fit, locked, predict
from train_planning_v2 import save
from train_recent_pooled_economic_rank import branch
import train_coverage_first_rank as core
import train_two_tail_rank as base
import validate_strong as standard

TEACHER = "planning-winning-offer-55"
SEED = 39847000
SHIFT = 2000
BOARDS = 72
TAPES = {"fit": 4, "hold": 6}
QUOTAS = {"fit": 14, "hold": 12}
FLOOR = {"fit": 8, "hold": 6}
MARGIN = .035
LABELS = ("both", "predecessor", "frozen")


def make(seed, order, seat, strict):
    sim, old = base.make(seed, order, seat, strict)
    return sim, (old, standard.bot("frozen", seed, seat))


def proposal(a, votes, legal):
    b, c = votes
    if b == c and b != a and b in legal:
        return "both", b
    if c == a and b != a and b in legal:
        return "predecessor", b
    if b == a and c != a and c in legal:
        return "frozen", c
    return None


def advance_all(sim, teachers, seat, action):
    offset = len(sim.game.events)
    sim.advance(action)
    for teacher in teachers:
        if hasattr(teacher, "observe"):
            teacher.observe(next(sim.game.resource_views(offset, (seat,))))


def capture(bot, teachers, v, a, step):
    if (v.phase != "main" or v.offer is not None or max(v.scores) >= 9
            or not 3 <= v.scores[v.seat] <= 7 or a.kind not in core.KINDS or a not in v.actions):
        return None
    legal = [m for m in v.actions if m.kind in core.KINDS and m.kind != a.kind]
    if not legal or any(m.kind in ("city", "settlement") for m in v.actions):
        return None
    if max(bot.score(v,m) for m in [a, *legal]) >= 100:
        return None
    shadows = deepcopy(teachers)
    votes = [t.choose(v) for t in shadows]
    if any(locked(t) for t in shadows):
        return None
    option = proposal(a,votes,legal)
    if option is None:
        return None
    tag, b = option
    root = initial(v)
    s, t = [core.signature(v,m,root) for m in (a,b)]
    if max(s[0],t[0]) >= 10:
        return None
    x = [v.turn/100, v.scores[v.seat]/10, max(w for j,w in enumerate(v.scores) if j != v.seat)/10,
         s[1], sum(v.hand)/12, *[z-y for y,z in zip(s,t,strict=True)],
         *[int(b.kind==k)-int(a.kind==k) for k in core.KINDS],
         (bot.score(v,b)-bot.score(v,a))/10]
    return dict(step=step, turn=v.turn, tag=tag, direction=f"{a.kind}>{b.kind}",
                votes=list(map(core.packed,votes)), actions=list(map(core.packed,(a,b))), x=x)


def census_job(args):
    seed, order, seat, strict = args
    sim, teachers = make(*args)
    result = dict(seed=seed, order=order, seat=seat, strict=strict, position=None)
    for i in range(20000):
        if sim.game.winner is not None:
            return result
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if v.seat==seat and not prior and not locked(bot):
            q=capture(bot,teachers,v,a,i)
            if q:
                return {**result,"position":q}
        advance_all(sim,teachers,seat,a)
    raise RuntimeError("Unfinished source")


def schedule(rows, fold):
    result, counts = [], {}
    for strict in (False, True):
        for tag in LABELS:
            q = [r for r in rows if r["position"] and r["strict"]==strict and r["position"]["tag"]==tag]
            q.sort(key=lambda r: sha256(f"{r['seed']}/{r['seat']}/{strict}".encode()).digest())
            counters=[Counter() for _ in range(3)]
            chosen=[]
            fields=("seed","seat","order")
            while q and len(chosen)<QUOTAS[fold]:
                r=min(q,key=lambda r: tuple(c[r[f]] for c,f in zip(counters,fields,strict=True)))
                q.remove(r)
                chosen.append(r)
                for c,f in zip(counters,fields,strict=True):
                    c[r[f]]+=1
            counts[f"{int(strict)}:{tag}"]=dict(positions=len(q)+len(chosen),
                                               selected=len(chosen), boards=len(counters[0]))
            result.extend(chosen)
    ready=all(x["selected"]>=FLOOR[fold] and x["boards"]>=FLOOR[fold]//2
              for x in counts.values())
    return counts,result if ready else []


def label(args):
    r,n=args
    p=r["position"]
    sim,teachers=make(*(r[k] for k in ("seed","order","seat","strict")))
    for i in range(p["step"]+1):
        bot,v=sim.decision()
        prior=locked(bot)
        a=bot.choose(v)
        if i<p["step"]:
            advance_all(sim,teachers,r["seat"],a)
    if v.seat!=r["seat"] or prior or locked(bot) or capture(bot,teachers,v,a,i)!=p:
        raise RuntimeError("Exact proposal did not replay")
    k,x=p["actions"][1]
    masks=((r["seed"]*8+r["seat"]*2+int(r["strict"]))*20000+i)*16
    keys=list(range(masks,masks+n))
    ys=[[branch(sim,m,t,r["seat"]) for m in (a,Action(k,tuple(x)))] for t in keys]
    return {**r,"position":{**p,"tapes":keys,"rollouts":ys}}


def vector(p, votes):
    return p["x"]+([int(p["tag"]==t) for t in LABELS] if votes else [])


def train(rows):
    return {m:fit([{"position":{**r["position"],"x":vector(r["position"],m=="vote")}}
                   for r in rows]) for m in ("public","vote")}


def metrics(rows, model):
    res={}
    for strict in (False,True):
        by={k:Counter() for k in LABELS}
        half=[Counter(),Counter()]
        edits=Counter()
        for r in rows:
            if r["strict"]!=strict:
                continue
            p=r["position"]
            choices=dict(anchor=0,all=1,agreement=int(p["tag"]=="both"))
            choices.update({k:int(predict(v,vector(p,k=="vote"))>=MARGIN) for k,v in model.items()})
            edits.update(choices)
            edits["different"]+=choices["public"]!=choices["vote"]
            for i,pair in enumerate(p["rollouts"]):
                h=half[int(i>=len(p["rollouts"])//2)]
                c=by[p["tag"]]
                h["n"]+=1
                c["n"]+=1
                for k,m in choices.items():
                    h[k]+=pair[m][0]
                    c[k]+=pair[m][0]
        wins={k:sum(x[k] for x in half) for k in half[0]}
        res["strict" if strict else "ordinary"]=dict(wins=wins,by_vote=by,halves=half,edits=edits)
    return res


def passes(results):
    return all(g["edits"]["vote"]>=6 and g["edits"]["different"]>=4
               and g["wins"]["vote"]>max(g["wins"][k] for k in ("anchor","public","agreement","all"))
               and all(h["vote"]>=max(h["anchor"],h["public"]) for h in g["halves"])
               for g in results.values())


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--boards",type=int,default=BOARDS)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    if not 0<a.boards<SHIFT or a.boards%6:
        p.error("Use complete, nonoverlapping order blocks")
    docs=Path("docs")
    catalog={r["id"]:r for r in json.loads((docs/"bots.json").read_text())}
    champion, graph, old=[(docs/catalog[i]["path"]).read_bytes() for i in (CONTROL,"graph-imitation",TEACHER)]
    if sha256(champion).hexdigest()!=PIN:
        raise ValueError("Unexpected incumbent")
    meta=dict(seed=a.seed,boards=a.boards,shift=SHIFT,tapes=TAPES,margin=MARGIN,
              champion_sha256=PIN,graph_sha256=sha256(graph).hexdigest(),teacher_sha256=sha256(old).hexdigest(),
              source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
              simulator_sha256=sha256(Path("simulator.py").read_bytes()).hexdigest(),
              revision=check_output(["git","rev-parse","HEAD"],text=True).strip())
    def raw(k,d):
        return core.write_raw(a.output.with_suffix(f".{k}.json.gz"),d)
    report=dict(meta=meta,gate={},hashes={},diagnostic_pass=False)
    with ProcessPoolExecutor(a.workers,initializer=base.start,
                             initargs=(str(docs/"runtime"),json.loads(champion),graph,json.loads(old))) as pool:
        models=None
        for fold, off in (("fit",0),("hold",SHIFT)):
            jobs=[(a.seed+off+i,i%6,s,b) for i in range(a.boards) for b in (False,True) for s in range(4)]
            census=list(pool.map(census_job,jobs,chunksize=3))
            report["hashes"][fold+".census"]=raw(fold+".census",census)
            counts,rows=schedule(census,fold)
            report["gate"][fold]=counts
            print(fold,"census",len(census),counts,flush=True)
            if not rows or (fold=="hold" and models is None):
                continue
            labelled=list(pool.map(label,((r,TAPES[fold]) for r in rows)))
            report["hashes"][fold]=raw(fold,labelled)
            if fold=="fit":
                models=train(labelled)
                mp=a.output.with_suffix(".model.json")
                save(mp,models)
                report["model_sha256"]=sha256(mp.read_bytes()).hexdigest()
                print("frozen",report["model_sha256"],flush=True)
            else:
                report["hold"]=metrics(labelled,models)
                report["diagnostic_pass"]=passes(report["hold"])
    save(a.output,report)
    print("done",report["diagnostic_pass"],flush=True)


if __name__=="__main__":
    main()
