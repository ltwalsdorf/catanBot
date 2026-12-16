"""Verify legal bank commitments and unchanged deterministic finish proofs."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path

from board import settlement_site_open
from planning_claim_bank import ARCH,FEATURES,options
from planning_winning_offer import WinningOfferBot
from run import Simulation
from simulator import bank_rate,COSTS
from train_claim_bank import init
from train_discard_horizon import seats_for
import validate_strong as standard


def check(job):
    seed,p,strict,cfg=job
    s=Simulation(seed,seats_for(cfg,seed,p,standard.ORDERS[seed%6],strict),resource_observers=True)
    c=Counter()
    for _ in range(20000):
        g=s.game
        if g.winner is not None:
            c.update(games=1,wins=int(g.winner==p))
            return c
        b,v=s.decision()
        focal=v.seat==p
        pending=b.cert_queue[0] if focal and b.cert_queue and b.cert_turn==v.turn and b.cert_queue[0] in v.actions and v.offer is None else None
        ref=deepcopy(b) if focal and v.phase=="main" and (any(a.kind=="bank" for a in v.actions) or len(s.actions)%11==0) else None
        a=b.choose(v)
        if pending:
            assert a==pending
            c["protected"]+=1
        if focal and b.last_certificate:
            shadow=deepcopy(g);rng=shadow.rng.getstate()
            for move in b.last_certificate:
                assert shadow.winner is None and shadow.active==p and shadow.actor==p
                shadow.validate(move);shadow.step(move);shadow.check_invariants()
            assert shadow.winner==p and rng==shadow.rng.getstate()
            c["proofs"]+=1
        if ref is not None:
            old=WinningOfferBot.choose(ref,v)
            choices=options(ref,v,old,bool(pending))
            c.update(matched=1,eligible=bool(choices),quotes=len(choices))
            if a!=old:
                assert a.kind=="bank" and not pending and not b.last_certificate and not b.last_winning_quote
                z=next(q for q in choices if q[0]==a)
                assert b.last_claim_bank[:-1]==(old,*z[:-1])
                _,site,dist,_,_,_=z
                assert settlement_site_open(v.buildings,site)
                g0=deepcopy(g);g1=deepcopy(g)
                for h,m in ((g0,old),(g1,a)):
                    h.validate(m);h.step(m);h.check_invariants()
                src,dst=a.args
                rate=bank_rate(v.board.ports,v.buildings,p,src)
                req=[x+dist*y for x,y in zip(COSTS["settlement"],COSTS["road"])]
                assert g1.players[p].cards[src]==v.hand[src]-rate>=req[src]
                assert g1.players[p].cards[dst]==v.hand[dst]+1
                assert sum(max(0,k-n) for k,n in zip(req,g1.players[p].cards))<sum(max(0,k-n) for k,n in zip(req,g0.players[p].cards))
                c["changed"]+=1;c[f"{old.kind}_to_bank"]+=1;c["engine_branches"]+=2
        s.advance(a)
    raise RuntimeError("Audit unfinished")


def main():
    p=ArgumentParser(description=__doc__)
    for k in ("pages","report","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--boards",type=int,default=38)
    p.add_argument("--seed",type=int,default=14861000)
    a=p.parse_args()
    r=json.loads(a.report.read_text());c=r["incumbent_config"]
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    fallback=r.get("candidate") is None
    cfg=r.get("candidate") or {**c,"architecture":ARCH,"claim_bank":{"weights":[.15]+[0.]*(len(FEATURES)-1),"floor":.05}}
    o={"diagnostic_only":fallback}
    with ProcessPoolExecutor(max_workers=5,initializer=init,initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        for strict in (False,True):
            n=Counter();jobs=((a.seed+500*strict+i,s,strict,cfg) for i in range(a.boards) for s in range(4))
            for row in pool.map(check,jobs,chunksize=2):n.update(row)
            o["strict" if strict else "mixed"]=dict(n)
    a.output.write_text(json.dumps(o,indent=2)+"\n")
    print(o,flush=True)

if __name__=="__main__":main()
