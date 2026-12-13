"""Audit second-offer legality, branches and same-turn win follow-through."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import json

from planning_winning_offer import WinningOfferBot
from run import Simulation
from simulator import Action
from train_winning_retry import init,build
from train_discard_horizon import seats_for
import validate_strong as standard


def probe(job):
    seed,f,strict,cfg=job
    sim=Simulation(seed,seats_for(cfg,seed,f,standard.ORDERS[seed%6],strict),resource_observers=True)
    out=Counter()
    attempts=[]
    last=None
    for _ in range(20000):
        g=sim.game
        if g.winner is not None:
            out.update(games=1,wins=int(g.winner==f))
            if last and last["confirmed"] and g.turn==last["turn"] and g.winner==f:
                out["retry_same_turn_wins"]+=1
                last["actual_win"]=True
            return out,attempts
        b,v=sim.decision()
        focal=v.seat==f
        ref=None
        pending=None
        old_refusal=b.refusal.refused if focal else None
        if focal:
            if b.cert_queue and b.cert_turn==v.turn and b.cert_queue[0] in v.actions and v.offer is None:
                pending=b.cert_queue[0]
            if old_refusal or len(sim.actions)%13==0:ref=deepcopy(b)
        a=b.choose(v)
        if pending:
            assert a==pending
            out["protected_suffix"]+=1
        if focal and b.last_certificate:
            line=b.last_certificate
            shadow=deepcopy(g);rng=shadow.rng.getstate()
            for move in line:
                assert shadow.actor==f and shadow.active==f and shadow.winner is None
                shadow.validate(move);shadow.step(move);shadow.check_invariants()
            assert shadow.winner==f and rng==shadow.rng.getstate()
            out["proofs"]+=1
        if focal and b.last_winning_quote and not b.last_winning_retry:
            out["initial_quotes"]+=1
        if ref is not None:
            prior=WinningOfferBot.choose(ref,v)
            out["matched"]+=1
            if old_refusal and not pending and v.phase=="main" and v.offer is None and prior.kind=="end":
                out["refusal_end_opportunities"]+=1
            if a!=prior:
                assert prior.kind=="end" and b.last_winning_retry and not b.cert_queue
                quote,proof,close,refused=b.last_winning_retry
                assert a==quote and a.kind=="offer" and a.args[0]!=refused==old_refusal[1]
                assert old_refusal[0]==v.turn and b.refusal.used and b.refusal.refused is None
                assert not last or last["turn"]!=g.turn
                g.validate(a);g.validate(prior)
                out["retry_quotes"]+=1
                last={"seed":seed,"focal":f,"turn":g.turn,"refused":refused,
                      "new_terms":a.args,"proof":[[m.kind,m.args] for m in proof],
                      "estimate":close,"legal_accept":False,"confirmed":False,"actual_win":False}
                attempts.append(last)
                shadow=deepcopy(g);shadow.step(a)
                if Action("accept") in shadow.legal_actions():
                    shadow.step(Action("accept"));shadow.step(Action("confirm"))
                    rng=shadow.rng.getstate()
                    for m in proof:
                        assert shadow.actor==f and shadow.active==f and shadow.winner is None
                        shadow.validate(m);shadow.step(m);shadow.check_invariants()
                    assert shadow.winner==f and shadow.rng.getstate()==rng
                    out["verified_conditional_retry"]+=1
                    last["legal_accept"]=True
        if last and g.turn==last["turn"] and g.offer and (
            g.offer.maker==f and (g.offer.target,g.offer.give,g.offer.take)==last["new_terms"]
        ):
            if a.kind in ("reject","accept","counter","confirm","cancel"):
                out[f"retry_{a.kind}"]+=1
                if a.kind=="confirm":last["confirmed"]=True
        sim.advance(a)
    raise RuntimeError("Unfinished retry audit")

def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--profile",default="rescue")
    p.add_argument("--boards",type=int,default=72)
    a=p.parse_args()
    c=json.loads((a.pages/"models/planning-robust-evolution-70.json").read_text())
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    cfg=build(c,a.profile)
    out={"audit_profile":a.profile}
    with ProcessPoolExecutor(max_workers=5,initializer=init,initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        for strict in (False,True):
            counts=Counter();attempts=[]
            jobs=((15161000+500*strict+i,s,strict,cfg) for i in range(a.boards) for s in range(4))
            for n,rows in pool.map(probe,jobs,chunksize=2):
                counts.update(n);attempts.extend(rows)
            out["strict" if strict else "mixed"]={"counts":counts,"attempts":attempts}
    a.output.write_text(json.dumps(out,indent=2)+"\n")
    print({k:v["counts"] for k,v in out.items() if isinstance(v,dict)},flush=True)

if __name__=="__main__":main()
