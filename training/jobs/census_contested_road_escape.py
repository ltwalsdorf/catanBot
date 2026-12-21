"""Census: paid road with an uncontested new site instead of a contested one."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
import gzip
import json

from board import EDGES, NEIGHBORS, TOUCHES
from planning_economy_beam import access
from simulator import available_road_sites
import train_coverage_first_rank as core
from train_expert_disagreement import locked
from train_graph_proposal_strata import setup
from train_planning_v2 import save

SEED = 50647000
BOARDS = 84
KEYS = ("seed","order","seat","strict")
MIN_BOARDS = 14


def footprint(vertices):
    return {x for p in vertices for x in (p,*NEIGHBORS[p])}


def threats(buildings, roads, seat):
    """Public rival distance-rule denial, now or after one legal road."""
    direct, step = set(), set()
    for j in range(4):
        if j == seat or buildings.count((j,1)) >= 5:
            continue
        here = set(access(buildings,roads,j))
        direct.update(here)
        for e in available_road_sites(buildings,roads,j):
            # Any new connected site after this legal road is one of its endpoints.
            for i in EDGES[e]:
                if buildings[i] is None and all(buildings[n] is None for n in NEIGHBORS[i]):
                    step.add(i)
    return footprint(direct), footprint(direct | step)


def pips(v,i):
    return sum(6-abs(7-v.board.numbers[t]) for t in TOUCHES[i] if v.board.numbers[t] and t!=v.robber)


def new_sites(v,a,old):
    roads = list(v.roads)
    roads[a.args[0]] = v.seat
    return set(access(v.buildings,tuple(roads),v.seat)) - old


def capture(bot,v,a,i,c):
    if (v.phase!="main" or v.offer is not None or a.kind!="road" or a not in v.actions
        or not 3<=v.scores[v.seat]<=8 or max(v.scores)>=9
        or any(b.kind in ("settlement","city") for b in v.actions)
        or v.buildings.count((v.seat,1))>=5 or bot.score(v,a)>=100):
        return None
    c["natural_paid_road"] += 1
    old = set(access(v.buildings,v.roads,v.seat))
    ns = new_sites(v,a,old)
    if not ns:
        return None
    c["new_natural_site"] += 1
    direct,via = threats(v.buildings,v.roads,v.seat)
    if not ns <= direct:
        return None
    c["natural_all_directly_contested"] += 1
    best = max(pips(v,x) for x in ns)
    alt=[]
    for b in v.actions:
        if b.kind!="road" or b==a:
            continue
        safe = new_sites(v,b,old) - via
        if not safe:
            continue
        val = bot.score(v,b)
        quality = max(pips(v,x) for x in safe)
        alt.append((quality,len(safe),val,b.args,b,sorted(safe)))
    if not alt:
        return None
    c["escape_one_road_safe"] += 1
    options = [x for x in alt if x[0]>=max(4,best-2) and bot.score(v,a)-8<=x[2]<100]
    if not options:
        return None
    c["escape_quality_and_score"] += 1
    quality,n,val,_,b,safe=max(options)
    return dict(step=i,turn=v.turn,actions=[core.packed(a),core.packed(b)], natural=sorted(ns),
                safe=safe, natural_pips=best,safe_pips=quality,delta=val-bot.score(v,a),
                x=[1,v.turn/100,v.scores[v.seat]/10,max(v.scores)/10,len(old),len(ns),n,
                   (quality-best)/12,(val-bot.score(v,a))/10,len(direct)/54,len(via)/54])


def trace(keys):
    s=core.source(*keys)
    c=Counter()
    first=None
    for i in range(20000):
        if s.game.winner is not None:
            return {**dict(zip(KEYS,keys,strict=True)),"funnel":dict(c),"menu":first}
        bot,v=s.decision()
        guard=locked(bot)
        a=bot.choose(v)
        if v.seat==keys[2] and not guard and not locked(bot):
            q=capture(bot,v,a,i,c)
            if q is not None and first is None:
                first=q
        s.advance(a)
    raise ValueError("Unfinished source")


def jobs():
    return [(SEED+i,i%6,p,s) for i in range(BOARDS) for p in range(4) for s in (False,True)]


def metrics(rows):
    out={}
    for s in (False,True):
        rs=[r for r in rows if r["strict"]==s]
        counts=Counter()
        for r in rs:
            counts.update(r["funnel"])
        eligible=[r for r in rs if r["menu"] is not None]
        out[str(int(s))]={"source_games":len(rs),"funnel":dict(counts),"menus":len(eligible),
                          "boards":len({r["seed"] for r in eligible})}
    return out


def pins():
    i,p=setup()
    return i,{**p,"source":sha256(Path(__file__).read_bytes()).hexdigest()}


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    ap.add_argument("--audit",action="store_true")
    args=ap.parse_args()
    p=args.output
    i,h=pins()
    raw=p.with_suffix(".census.json.gz")
    if args.audit:
        r=json.loads(p.read_bytes())
        assert r["pins"]==h and sha256(raw.read_bytes()).hexdigest()==r["raw_sha256"]
        data=json.loads(gzip.decompress(raw.read_bytes()))
        assert [tuple(x[k] for k in KEYS) for x in data]==jobs()
        assert metrics(data)==r["results"]
        core.core.init(*i)
        replays=0
        for strict in (False,True):
            rows=[x for x in data if x["strict"]==strict]
            picks=[max(rows,key=lambda x:x["funnel"].get("natural_all_directly_contested",0))]
            picks += [x for x in rows if x["menu"] is not None][:3]
            for row in picks:
                assert trace(tuple(row[k] for k in KEYS))==row
                replays+=1
        save(p.with_suffix(".audit.json"),dict(passed=True,exact_replays=replays,
             report_sha256=sha256(p.read_bytes()).hexdigest()))
        print("audit passed",replays)
        return
    with ProcessPoolExecutor(args.workers,initializer=core.core.init,initargs=i) as pool:
        data=list(pool.map(trace,jobs(),chunksize=2))
    m=metrics(data)
    r=dict(seed=SEED,boards=BOARDS,pins=h,raw_sha256=core.write_raw(raw,data),
           base=check_output(["git","rev-parse","HEAD"],text=True).strip(),
           results=m,coverage_floor=MIN_BOARDS,supported=all(x["boards"]>=MIN_BOARDS for x in m.values()))
    save(p,r)
    print(r)

if __name__=="__main__":
    main()
