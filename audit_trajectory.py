"""Check same-state score adjustments and replay exact winning suffixes."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import json
from run import Simulation
from simulator import Action
from train_trajectory import init,build
from train_discard_horizon import seats_for
import validate_strong as standard


def audit(job):
    seed,focal,strict,cfg=job
    sim=Simulation(seed,seats_for(cfg,seed,focal,standard.ORDERS[seed%6],strict),resource_observers=True)
    c=Counter()
    for _ in range(20000):
        g=sim.game
        if g.winner is not None:
            c.update(games=1,wins=int(g.winner==focal))
            return c
        bot,v=sim.decision()
        f=v.seat==focal
        pending=(bot.cert_queue[0] if f and bot.cert_queue and bot.cert_turn==v.turn
                 and bot.cert_queue[0] in v.actions and v.offer is None else None)
        ref=deepcopy(bot) if f and (v.phase in ("main","robber") and v.offer is None
                                   or v.phase.startswith("setup") or len(sim.actions)%13==0) else None
        action=bot.choose(v)
        if pending:
            assert action==pending
            c["protected_suffix"]+=1
        if f and bot.last_certificate:
            g2=deepcopy(g);rng=g2.rng.getstate()
            for x in bot.last_certificate:
                assert g2.winner is None and g2.active==focal and g2.actor==focal
                g2.validate(x);g2.step(x);g2.check_invariants()
            assert g2.winner==focal and g2.rng.getstate()==rng
            c["proofs"]+=1
        if f and bot.last_winning_quote:
            g2=deepcopy(g)
            assert action==bot.last_winning_quote[0]
            g2.step(action)
            if Action("accept") in g2.legal_actions():
                g2.step(Action("accept"));g2.step(Action("confirm"))
                rng=g2.rng.getstate()
                for x in bot.last_winning_quote[1]:
                    g2.validate(x);g2.step(x);g2.check_invariants()
                assert g2.winner==focal and g2.rng.getstate()==rng
                c["certified_after_legal_accept"]+=1
        if ref is not None:
            ref.trajectory=(*ref.trajectory[:-1],0.)
            old=ref.choose(v)
            c["matched"]+=1
            if action!=old:
                assert not pending and not bot.last_certificate
                assert bot.last_trajectory_scores>0 and v.phase in ("main","robber") and v.offer is None
                g.validate(old);g.validate(action)
                c["changed"]+=1
                c[f"change/{old.kind}/{action.kind}"]+=1
                c["after_history"]+=bot.history.tempo(v) is not None
            if f and v.phase=="main":
                assert all(t%4==focal and t<=v.turn for t,_ in bot.history.samples)
        sim.advance(action)
    raise RuntimeError("Unfinished trajectory audit")


def main():
    p=ArgumentParser(description=__doc__)
    for name in ("pages","output"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--boards",type=int,default=24)
    p.add_argument("--profile",default="trajectory")
    a=p.parse_args()
    p=a.pages/"models/planning-robust-evolution-70.json"
    c=json.loads(p.read_text())
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    cfg=build(c,a.profile)
    results={"audit_profile":a.profile}
    with ProcessPoolExecutor(max_workers=5,initializer=init,initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        for strict in (False,True):
            jobs=((15061000+500*strict+i,s,strict,cfg) for i in range(a.boards) for s in range(4))
            x=Counter()
            for r in pool.map(audit,jobs,chunksize=2): x.update(r)
            results["strict" if strict else "mixed"]=x
    a.output.write_text(json.dumps(results,indent=2)+"\n")
    print(results,flush=True)

if __name__=="__main__":main()
