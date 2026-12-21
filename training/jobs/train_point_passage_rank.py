"""Use a competing public point-milestone target for legal economic move ranking."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import gzip
import json
from pathlib import Path
from subprocess import check_output

from simulator import Action
from train_expert_disagreement import fit, locked, predict
from train_first_menu_prevalence_rank import digest
from train_planning_v2 import save
from train_recent_pooled_economic_rank import dice, memory, sampled_future
import train_terminal_clock_rank as clock

SEED = 52047000
BOARDS = 48
QUOTA = {"fit":16,"hold":12}
TAPES = {"fit":6,"hold":8}
HORIZON = 12
STEP = 2
MARGIN = .04
KEYS = clock.KEYS


def configure():
    clock.SEED, clock.BOARDS, clock.QUOTA = SEED, BOARDS, QUOTA
    clock.configure()


def milestone(base, scores, seat):
    own = scores[seat]-base[seat] >= STEP
    rival = any(scores[p]-base[p] >= STEP for p in range(4) if p != seat)
    return (int(own)-int(rival)) if (own or rival) else None


def branch(sim, a, key, seat):
    s = deepcopy(sim, memory(sim))
    g = s.game
    g.dice = dice(key ^ 0x326D59)
    sampled_future(g, key ^ 0x326D3A)
    start = g.turn
    base = tuple(g.score(p) for p in range(4))
    event, when = None, None
    g.validate(a)
    s.advance(a)
    for _ in range(20000):
        if event is None and g.turn <= start+HORIZON:
            event = milestone(base,tuple(g.score(p) for p in range(4)),seat)
            if event is not None:
                when = g.turn-start
        if g.winner is not None:
            return [int(g.winner==seat),g.turn,event,when]
        b,v = s.decision()
        s.advance(b.choose(v))
    raise ValueError("Incomplete continuation")


def labels(job):
    r,n = job
    p = r["position"]
    s = clock.core.source(*(r[k] for k in KEYS))
    for i in range(p["step"]+1):
        bot,v = s.decision()
        prior = locked(bot)
        a = bot.choose(v)
        if i != p["step"]:
            s.advance(a)
    if v.seat != r["seat"] or prior or locked(bot) or clock.source.capture(bot,v,a,i) != p:
        raise ValueError("Natural prefix mismatch")
    moves = [Action(k,tuple(z)) for k,z in p["actions"]]
    assert moves[0] == a and all(m in v.actions for m in moves)
    s.game.__dict__.pop("dice", None)
    key = ((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+i
    ts = list(range(key*16,key*16+n))
    return dict(r,position=dict(p,tapes=ts,rollouts=[[branch(s,m,t,r["seat"]) for m in moves] for t in ts]))


def passage(o):
    _,_,event,elapsed = o
    return 0. if event is None else event/(1+elapsed/6)


def heads(data):
    def samples(k):
        return [{"position":dict(r["position"],rollouts=[
            [[o[0]+k*passage(o),o[1]] for o in t] for t in r["position"]["rollouts"]])}
            for r in data]
    return dict(binary=fit(samples(0.)),passage=fit(samples(.30)))


def measure(rows,m):
    out = {}
    for strict in (False,True):
        ps = [r["position"] for r in rows if r["strict"]==strict]
        b = [predict(m["binary"],p["x"]) for p in ps]
        q = [predict(m["passage"],p["x"]) for p in ps]
        edit = {i for i,x in enumerate(q) if x>=MARGIN}
        same = set(sorted(range(len(ps)),key=lambda i:(-b[i],i))[:len(edit)])
        choices = dict(natural=set(),always=set(range(len(ps))),binary={i for i,x in enumerate(b) if x>=MARGIN},
                       equal=same,passage=edit)
        out[str(int(strict))]=dict(positions=len(ps),tapes=sum(len(p["tapes"]) for p in ps),
            directions={k:sum(p["direction"]==k for p in ps) for k in sorted({p["direction"] for p in ps})},
            edits={k:len(v) for k,v in choices.items()}, different=len(edit^same),
            event_counts={str(j):[sum(t[i][2]==j for p in ps for t in p["rollouts"]) for i in (0,1)]
                          for j in (None,-1,0,1)},
            wins={k:[sum(t[int(i in v)][0] for i,p in enumerate(ps)
                 for t in p["rollouts"][j*len(p["tapes"])//2:(j+1)*len(p["tapes"])//2]) for j in (0,1)]
                 for k,v in choices.items()})
    return out


def gate(held):
    for d in held.values():
        w=d["wins"]
        v=w["passage"]
        if d["different"]<2 or min(v[i]-w["natural"][i] for i in (0,1))<0 or any(
            sum(v)<sum(w[k])+2 for k in ("natural","always","binary","equal")):
            return False
    return True


def setup():
    i,h=clock.setup()
    return i,{**h,"point_passage":digest(Path(__file__))}


def run(p,workers):
    i,h=setup()
    o=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(), seeds=[SEED,SEED+2000],
           pins=h, files={}, coverage={}, gate=False, scope="conditional diagnostic")
    with ProcessPoolExecutor(workers,initializer=clock.core.core.init,initargs=i) as pool:
        for fold in ("fit","hold"):
            rows=list(pool.map(clock.source.census,clock.fw.jobs(fold),chunksize=2))
            o["files"][fold+"_census"]=clock.core.write_raw(p.with_suffix(f".{fold}_census.gz"),rows)
            o["coverage"][fold]=clock.fw.coverage(rows)
            sel=clock.fw.select(rows,fold)
            print(fold,o["coverage"][fold],len(sel),flush=True)
            if not sel:
                break
            data=list(pool.map(labels,((r,TAPES[fold]) for r in sel)))
            o["files"][fold+"_labels"]=clock.core.write_raw(p.with_suffix(f".{fold}_labels.gz"),data)
            if fold=="fit":
                m=heads(data)
                f=p.with_suffix(".model.json")
                save(f,m)
                o["files"]["model"]=digest(f)
            o[fold]=measure(data,m)
            if fold=="hold":
                o["gate"]=gate(o[fold])
            save(p,o)
            print(fold,o[fold],flush=True)
    save(p,o)


def audit(p):
    o=json.loads(p.read_bytes())
    i,h=setup()
    assert o["pins"]==h and o["seeds"]==[SEED,SEED+2000]
    clock.core.core.init(*i)
    def read(k):
        f=p.with_suffix(".model.json" if k=="model" else f".{k}.gz")
        assert digest(f)==o["files"][k]
        return json.loads(f.read_bytes() if k=="model" else gzip.decompress(f.read_bytes()))
    seen,used=set(),set()
    checks=0
    for fold in ("fit","hold"):
        if fold not in o["coverage"]:
            assert not o["gate"]
            break
        census=read(fold+"_census")
        keys=[tuple(r[k] for k in KEYS) for r in census]
        assert keys==clock.fw.jobs(fold) and not seen.intersection(k[0] for k in keys)
        seen.update(k[0] for k in keys)
        assert clock.fw.coverage(census)==o["coverage"][fold]
        sel=clock.fw.select(census,fold)
        if not sel:
            assert not o["gate"] and fold not in o
            break
        data=read(fold+"_labels")
        for r,z in zip(sel,data,strict=True):
            q=z["position"]
            assert {**z,"position":{k:q[k] for k in r["position"]}}==r
            key=((r["seed"]*4+r["seat"])*2+int(r["strict"]))*20000+q["step"]
            assert q["tapes"]==list(range(key*16,key*16+TAPES[fold])) and not used.intersection(q["tapes"])
            used.update(q["tapes"])
            for pair in q["rollouts"]:
                assert len(pair)==2
                for win,end,event,elapsed in pair:
                    assert win in (0,1) and end>=q["turn"] and event in (None,-1,0,1)
                    assert (elapsed is None if event is None else 0<=elapsed<=min(HORIZON,end-q["turn"]))
        for strict in (False,True):
            r,z=next((r,z) for r,z in zip(sel,data,strict=True) if r["strict"]==strict)
            assert labels((r,TAPES[fold]))==z
            checks+=1
        if fold=="fit":
            m=read("model")
            assert heads(data)==m
        assert measure(data,m)==o[fold]
        if fold=="hold":
            assert gate(o[fold])==o["gate"]
    d=dict(passed=True,exact_replays=checks,boards=len(seen),branches=2*len(used),report_sha256=digest(p))
    save(p.with_suffix(".audit.json"),d)
    print(d)


if __name__=="__main__":
    configure()
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--workers",type=int,default=7)
    ap.add_argument("--audit",action="store_true")
    a=ap.parse_args()
    audit(a.output) if a.audit else run(a.output,a.workers)
