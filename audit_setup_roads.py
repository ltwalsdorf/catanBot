"""Replay legal setup-road changes and actual end-of-setup frontiers."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from hashlib import sha256
import json
from board import EDGES,settlement_site_open
from planning_snake import board_features
from planning_road_frontier import reachable
from planning_setup_roads import opportunity
from planning_winning_offer import WinningOfferBot
from run import Simulation
from train_setup_roads import init,build
import train_discard_horizon as runner
import validate_strong as standard

def audit(job):
    seed,f,cfg,strict=job
    s=Simulation(seed,runner.seats_for(cfg,seed,f,standard.ORDERS[seed%6],strict),resource_observers=True)
    matched=Counter()
    raw=[]
    changed=False
    for _ in range(20000):
        g=s.game
        if g.winner is not None:
            matched["games"]+=1
            matched["wins"]+=int(g.winner==f)
            return matched,raw
        b,v=s.decision()
        fturn=v.seat==f
        pending=b.cert_queue[0] if fturn and b.cert_queue and b.cert_turn==v.turn and b.cert_queue[0] in v.actions and v.offer is None else None
        ref=None
        if fturn and (v.phase.startswith("setup") or len(s.actions)%17==0):
            # On the identical state and RNG, bypass only the new setup layer.
            shadow=deepcopy(b)
            ref=WinningOfferBot.choose(shadow,v)
            matched["same_state_checks"]+=1
        a=b.choose(v)
        if pending:
            assert a==pending
            matched["protected"]+=1
        if fturn and b.last_certificate:
            h=deepcopy(g);rng=h.rng.getstate()
            for x in b.last_certificate:
                assert h.active==f and h.actor==f and h.winner is None
                h.validate(x);h.step(x);h.check_invariants()
            assert h.winner==f and h.rng.getstate()==rng
            matched["proofs"]+=1
        if ref is not None and a!=ref:
            assert v.phase=="setup_road" and a in v.actions and ref in v.actions
            assert not b.last_certificate and b.last_setup_road[:2]==(ref,a)
            matched["changed_setup"]+=1
            matched["changed_first" if g.setup<4 else "changed_second"]+=1
            if not changed:
                # Both branches start at the exact same setup position. Use the
                # normal bots in each branch, disabling further interventions.
                def outcome(move):
                    memo={}
                    for z in s.bots:
                        model=getattr(getattr(z,"bot",z),"model",None)
                        if model is not None:memo[id(model)]=model
                    q=deepcopy(s,memo)
                    own=q.bots[f]
                    own.setup_roads=(own.setup_roads[0],0,0,0)
                    selected=move.args[0]
                    q.advance(move)
                    while q.game.phase.startswith("setup"):
                        y,w=q.decision();q.advance(y.choose(w))
                    m=q.game
                    buildings=tuple(m.buildings);r=tuple(m.roads)
                    p=board_features(m.board)
                    assert r[selected]==f and any(buildings[v] and buildings[v][0]==f for v in EDGES[selected])
                    allfront=reachable(buildings,r,f,2)
                    bare=r[:selected]+(None,)+r[selected+1:]
                    risk=opportunity(p,buildings,bare,f,selected,True)
                    first=None
                    for _ in range(1500):
                        if m.turn>=24 or m.winner is not None:break
                        y,w=q.decision();k=y.choose(w)
                        if w.seat==f and k.kind=="settlement":
                            first=m.turn
                            break
                        q.advance(k)
                    return [round(risk,7),len(allfront),sum(d<=1 for _,d in allfront),first]
                old=outcome(ref);new=outcome(a)
                raw.append([seed,f,g.setup,ref.args[0],a.args[0],old,new])
                changed=True
        s.advance(a)
    raise RuntimeError("Unfinished audit game")

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--boards",type=int,default=20)
    p.add_argument("--profile",default="competition")
    a=p.parse_args()
    model=a.pages/"models/planning-robust-evolution-70.json"
    c=json.loads(model.read_text())
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    g=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    cfg=build(c,a.profile)
    result={}
    with ProcessPoolExecutor(max_workers=4,initializer=init,initargs=(str(a.pages/"runtime"),c,g)) as pool:
        for strict in (False,True):
            jobs=((14761000+100*strict+i,s,cfg,strict) for i in range(a.boards) for s in range(4))
            counts=Counter();rows=[]
            for n,r in pool.map(audit,jobs,chunksize=2):
                counts.update(n);rows.extend(r)
            result["strict" if strict else "mixed"]={"counts":counts,"first_changed_pairs":rows}
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print({k:v["counts"] for k,v in result.items()})

if __name__=="__main__":main()
