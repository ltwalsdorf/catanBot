"""Find genuine cross-family decisions under visible score pressure."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from subprocess import check_output

from train_first_menu_prevalence_rank import KEYS, core, digest, locked
from train_graph_proposal_strata import setup
from train_planning_v2 import save

SEEDS={"discovery":51647000,"replication":51649000}
BOARDS=96
FLOOR=12
HORIZON=4


def phase(v):
    """Use the focal view, which includes its own points and only visible rival points."""
    own=v.scores[v.seat]
    rival=max(v.scores[:v.seat]+v.scores[v.seat+1:])
    if v.phase!="main" or v.offer is not None or not 5<=own<=8 or rival not in (7,8,9):
        return None
    return ("seven" if rival==7 else "eight_plus")+("/close" if rival-own<=1 else "/behind")


def options(bot,v,a,step,known,cell):
    if a.kind not in core.KINDS or a not in v.actions:
        return {}
    types={b.kind for b in v.actions if b.kind in core.KINDS and b.kind!=a.kind}
    want={k for k in types if f"{cell}/{a.kind}>{k}" not in known}
    if not want:
        return {}
    values=[(bot.score(v,b),b) for b in v.actions if b.kind in core.KINDS]
    if any(score>=100 for score,_ in values):
        return {}
    root=core.initial(v)
    anchor=core.signature(v,a,root)
    if anchor[0]>=10:
        return {}
    score0=bot.score(v,a)
    out={}
    for k in sorted(want):
        score1,b=max((q for q in values if q[1].kind==k),key=lambda q:(q[0],q[1].args))
        sig=core.signature(v,b,root)
        if sig==anchor or sig[0]>=10 or score1<score0-8:
            continue
        out[f"{cell}/{a.kind}>{k}"]=dict(step=step,turn=v.turn,scores=list(v.scores),
            actions=[core.packed(a),core.packed(b)],score_gap=score1-score0,
            contrast=[y-x for x,y in zip(anchor,sig,strict=True)])
    return out


def trace(k):
    s=core.source(*k)
    seat=k[2]
    found,first={},{}
    for i in range(20000):
        if s.game.winner is not None:
            return {**dict(zip(KEYS,k,strict=True)),"winner":s.game.winner,"end_turn":s.game.turn,
                    "first":first,"menus":found}
        b,v=s.decision()
        guard=locked(b)
        a=b.choose(v)
        if v.seat==seat and s.game.active==seat and (c:=phase(v)):
            first.setdefault(c,v.turn)
            if not guard and not locked(b):
                found.update(options(b,v,a,i,found,c))
        s.advance(a)
    raise RuntimeError("Source game did not finish")


def jobs(fold):
    return [(SEEDS[fold]+i,i%6,p,s) for i in range(BOARDS)
            for p in range(4) for s in (False,True)]


def urgent_loss(r,m):
    return r["winner"]!=r["seat"] and 0<=r["end_turn"]-m["turn"]<=HORIZON


def prevalence(rows):
    out={}
    for strict in (False,True):
        rs=[r for r in rows if r["strict"]==strict]
        tally={}
        urgent_boards={}
        boards={}
        for r in rs:
            for k,m in r["menus"].items():
                c=tally.setdefault(k,Counter())
                c["exposed"]+=1
                c["eventual_loss"]+=r["winner"]!=r["seat"]
                c["loss_in_four"]+=urgent_loss(r,m)
                boards.setdefault(k,set()).add(r["seed"])
                if urgent_loss(r,m):
                    urgent_boards.setdefault(k,set()).add(r["seed"])
        out[str(int(strict))]=dict(source_games=len(rs),
            first=dict(Counter(c for r in rs for c in r["first"])),
            no_window=sum(not r["first"] for r in rs),no_menu=sum(not r["menus"] for r in rs),
            cells={k:{**v,"boards":len(boards[k]),"urgent_loss_boards":len(urgent_boards.get(k,()))}
                   for k,v in sorted(tally.items())})
    return out


def candidates(discovery):
    """Rank urgency for future sampling, not estimated treatment effect."""
    u,v=(discovery[k]["cells"] for k in ("0","1"))
    ranked=[]
    for k in u.keys()&v.keys():
        a,b=u[k],v[k]
        if not k.startswith("eight_plus/") or min(a["boards"],b["boards"])<FLOOR:
            continue
        ranked.append((min(a["urgent_loss_boards"],b["urgent_loss_boards"]),min(a["boards"],b["boards"]),k))
    return [k for _,_,k in sorted(ranked,key=lambda r:(-r[0],-r[1],r[2]))[:8]]


def pins():
    i,h=setup()
    return i,{**h,"pressure_census":digest(Path(__file__))}


def run(p,workers):
    i,h=pins()
    result=dict(base=check_output(["git","rev-parse","HEAD"],text=True).strip(),pins=h,
                seeds=SEEDS,boards=BOARDS,horizon=HORIZON,floor=FLOOR,folds={})
    with ProcessPoolExecutor(workers,initializer=core.core.init,initargs=i) as pool:
        for f in SEEDS:
            rows=list(pool.map(trace,jobs(f),chunksize=2))
            rollup=prevalence(rows)
            result["folds"][f]=dict(sha=core.write_raw(p.with_suffix(f".{f}.gz"),rows),coverage=rollup)
            if f=="discovery":
                result["nominated"]=candidates(rollup)
            result["folds"][f]["nominated_counts"]={
                k:{s:v["cells"].get(k) for s,v in rollup.items()} for k in result["nominated"]}
            save(p,result)
            print(f,result["folds"][f]["nominated_counts"],flush=True)


def audit(p):
    i,h=pins()
    out=json.loads(p.read_bytes())
    assert out["pins"]==h and out["seeds"]==SEEDS
    core.core.init(*i)
    checks=0
    seen=set()
    for f,t in out["folds"].items():
        file=p.with_suffix(f".{f}.gz")
        assert digest(file)==t["sha"]
        rows=json.loads(gzip.decompress(file.read_bytes()))
        ks=[tuple(r[k] for k in KEYS) for r in rows]
        assert ks==jobs(f) and not seen.intersection(k[0] for k in ks)
        seen.update(k[0] for k in ks)
        r=prevalence(rows)
        assert r==t["coverage"]
        if f=="discovery":
            assert candidates(r)==out["nominated"]
        assert t["nominated_counts"]=={k:{s:v["cells"].get(k) for s,v in r.items()} for k in out["nominated"]}
        for x in rows:
            for k,m in x["menus"].items():
                c,d=k.rsplit("/",1)
                assert x["first"][c]<=m["turn"]<=x["end_turn"]
                assert d==">".join(a[0] for a in m["actions"])
                assert len(m["contrast"])==11 and any(m["contrast"]) and m["score_gap"]>=-8
        for s in (False,True):
            group=[r for r in rows if r["strict"]==s]
            for lose in (False,True):
                q=max((r for r in group if (r["winner"]!=r["seat"])==lose),key=lambda r:len(r["menus"]))
                assert trace(tuple(q[k] for k in KEYS))==q
                checks+=1
    d=dict(passed=True,exact_replays=checks,report_sha256=digest(p))
    save(p.with_suffix(".audit.json"),d)
    print(d)


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=7)
    ap.add_argument("--audit",action="store_true")
    a=ap.parse_args()
    if a.audit:
        audit(a.output)
    else:
        run(a.output,a.workers)
