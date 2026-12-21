"""Fixed 1008-game-per-policy panels for the frozen launch-flexibility first settlement."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from gzip import decompress
from hashlib import sha256
import json
from pathlib import Path

from train_expert_disagreement import locked
from train_planning_v2 import save
import train_snake_launch_portfolio as probe
from train_recent_pooled_economic_rank import dice
from simulator import Action
import train_discard_horizon as baseline
from validate_strong import ORDERS

START={"ordinary":50447000,"strict":50449000}
BLOCK=42
SHARDS=6
ROOT=Path("experiments/challengers/485")
FRAME="classic-knight-preroll-v1"


def keys(index):
    k0=BLOCK*index
    return [(style,base+i,seat,i%6) for style,base in START.items()
            for i in range(k0,k0+BLOCK) for seat in range(4)]


SOURCE_HASH="672fa8c37ee66b304ebe8c9e8d894f7821394586edb6410b8918fba287f019af"


def choice(s,seat,enabled):
    b,v=s.decision()
    guard=locked(b)
    a=b.choose(v)
    p=None
    if (enabled and v.seat==seat and v.phase=="setup_settlement" and a.kind=="settlement"
        and not any(z and z[0]==seat for z in v.buildings) and not guard and not locked(b)):
        p=probe.capture(b,v,a)
        if p is not None:
            new=Action("settlement",tuple(p["actions"][1]))
            if new not in v.actions or new==a or tuple(p["actions"][0])!=a.args:
                raise ValueError("Unchanged or illegal opening intervention")
            p={"actions":p["actions"],"phase":v.phase}
            a=new
    return a,p


def game(style,seed,seat,order,enabled):
    s=probe.core.source(seed,order,seat,style=="strict")
    # Matched dice for both arms, independently generated from the game-board seed.
    # Initial deck and random stream otherwise come from the same original game seed.
    s.game.dice=dice(seed*4+seat ^ 0x48524011)
    changes=[]
    for _ in range(20000):
        a,p=choice(s,seat,enabled)
        if p:
            if changes:
                raise ValueError("Second opening intervention")
            changes.append(p)
        s.advance(a)
        if s.game.winner is not None:
            return {"winner":s.game.winner,"vp":s.game.score(seat,True),"turn":s.game.turn,
                    "edits":changes,"action_hash":sha256(json.dumps(
                        [[a.kind,a.args] for a in s.actions],separators=(",",":")).encode()).hexdigest()}
    raise RuntimeError("Unfinished full game")


def pair(key):
    style,seed,seat,order=key
    a=game(*key,False)
    b=game(*key,True)
    if not b["edits"] and a["action_hash"]!=b["action_hash"]:
        raise ValueError("An unedited game changed")
    return dict(style=style,seed=seed,seat=seat,order=order,incumbent=a,candidate=b)


def protocol():
    init,pins=probe.framework.setup()
    if sha256(Path(probe.__file__).read_bytes()).hexdigest()!=SOURCE_HASH:
        raise ValueError("Do not change the Ch484 nominee after seeing held outcomes")
    pins={**pins,**{p:sha256(Path(p).read_bytes()).hexdigest() for p in (
        "run.py","training/jobs/train_snake_launch_portfolio.py","planning_snake.py","training/jobs/train_recent_pooled_economic_rank.py","training/jobs/train_discard_horizon.py",
        "training/jobs/train_coverage_first_rank.py","training/evaluation/validate_strong.py",
        "training/evaluation/validate_launch_portfolio.py")}}
    meta=dict(starts=START,boards_per_lineup=BLOCK*SHARDS,shards=SHARDS,boards_per_shard=BLOCK,
              games_per_policy_per_lineup=4*BLOCK*SHARDS,orders=[list(o) for o in ORDERS],
              ruleset=FRAME,pins=pins,design="exact Ch484 fixed nominee once at first settlement, no refit; shared board, deck and independent dice seed",
              next_minimum_pp_each=1.5)
    return init,meta


def get(index):
    return ROOT/f"shard-{index}.json.gz"


def verified(index):
    p=get(index)
    raw=p.read_bytes()
    rows=json.loads(decompress(raw))
    assert [tuple(r[k] for k in ("style","seed","seat","order")) for r in rows]==keys(index)
    for r in rows:
        for name in ("incumbent","candidate"):
            assert type(r[name]["winner"]) is int and 0<=r[name]["winner"]<4
        assert not r["incumbent"]["edits"]
        if not r["candidate"]["edits"]:
            assert r["candidate"]["action_hash"]==r["incumbent"]["action_hash"]
        assert len(r["candidate"]["edits"])<=1
        for e in r["candidate"]["edits"]:
            assert e["phase"]=="setup_settlement" and e["actions"][0]!=e["actions"][1]
            assert all(len(x)==1 and 0<=x[0]<54 for x in e["actions"])
    return rows,sha256(raw).hexdigest()


def status(meta):
    have=[i for i in range(SHARDS) if get(i).exists()]
    groups={i:verified(i) for i in have}
    out=dict(protocol=meta,completed_shards={str(i):groups[i][1] for i in have},
             completed_per_policy_per_lineup=4*BLOCK*len(have),complete=len(have)==SHARDS)
    if out["complete"]:
        allrows=[r for i in have for r in groups[i][0]]
        out["panels"]={}
        for style,seed in START.items():
            rows=[r for r in allrows if r["style"]==style]
            packed={}
            for k in ("incumbent","candidate"):
                packed[k]=[[seed+i,sum(r[k]["winner"]==r["seat"] for r in rows[4*i:4*i+4]),
                            4,0,sum(r[k]["vp"] for r in rows[4*i:4*i+4])] for i in range(BLOCK*SHARDS)]
            summary=baseline.describe(packed,seed,BLOCK*SHARDS)
            del summary["results"]
            summary["edited_games"]=sum(bool(r["candidate"]["edits"]) for r in rows)
            out["panels"][style]=summary
    return out


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--shards",type=int,nargs="+",required=True)
    p.add_argument("--workers",type=int,default=7)
    a=p.parse_args()
    init,meta=protocol()
    existing=ROOT/"status.json"
    if existing.exists() and json.loads(existing.read_bytes())["protocol"]!=meta:
        raise RuntimeError("Frozen panel or policy changed")
    with ProcessPoolExecutor(a.workers,initializer=probe.core.core.init,initargs=init) as pool:
        for i in a.shards:
            if not 0<=i<SHARDS:
                raise ValueError(i)
            if get(i).exists():
                verified(i)
                continue
            rows=list(pool.map(pair,keys(i),chunksize=2))
            tmp=get(i).with_suffix(".tmp")
            probe.core.write_raw(tmp,rows)
            tmp.replace(get(i))
            report=status(meta)
            pending=existing.with_suffix(".tmp")
            save(pending,report)
            pending.replace(existing)
            print(f"Shard {i}: {report['completed_per_policy_per_lineup']} completed games per policy/lineup",
                  flush=True)


if __name__=="__main__":
    main()
