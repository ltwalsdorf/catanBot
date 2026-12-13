"""Replay proved wins and compare active policy and exact fallback at matched states."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import json
from run import Simulation
from simulator import Action
from train_partner_condition import init,parties,make

def audit(job):
    cfg,seed,focal=job
    bots,labels=parties(cfg,seed,focal,seed%6)
    sim=Simulation(seed,bots,resource_observers=True)
    g=sim.game
    out=Counter()
    for _ in range(20000):
        if g.winner is not None:
            out.update(games=1,wins=int(g.winner==focal))
            return out
        b,v=sim.decision()
        if v.seat!=focal:
            sim.advance(b.choose(v))
            continue
        pending=(b.cert_queue[0] if b.cert_queue and b.cert_turn==v.turn and b.cert_queue[0] in v.actions
                 and v.offer is None else None)
        eligible={s for s in range(4) if s!=focal and b.active(v,s)}
        shadow=deepcopy(b) if v.phase=="main" or v.phase.startswith("setup") else None
        a=b.choose(v)
        assert b.prices.turn==g.turn
        if pending:
            assert a==pending
            out["protected_suffix"]+=1
        if b.last_certificate:
            line=b.last_certificate
            g2=deepcopy(g)
            rng=g2.rng.getstate()
            assert a==line[0]
            for move in line:
                assert g2.active==focal and g2.actor==focal
                g2.validate(move)
                g2.step(move)
                g2.check_invariants()
            assert g2.winner==focal and g2.rng.getstate()==rng
            out["proofs"]+=1
        if b.last_winning_quote:
            assert a==b.last_winning_quote[0] and not b.cert_queue
            g2=deepcopy(g)
            g2.step(a)
            if Action("accept") in g2.legal_actions():
                g2.step(Action("accept"));g2.step(Action("confirm"))
                rng=g2.rng.getstate()
                for move in b.last_winning_quote[1]:
                    g2.validate(move);g2.step(move);g2.check_invariants()
                assert g2.winner==focal and g2.rng.getstate()==rng
                out["proofs_after_legal_accept"]+=1
        if shadow is not None:
            shadow.active=lambda v,s:False
            prior=shadow.choose(v)
            out["matched"]+=1
            if a!=prior:
                assert eligible and not pending and not b.last_certificate
                assert not v.phase.startswith("setup")
                g.validate(prior)
                g.validate(a)
                rivals=[]
                if v.offer:
                    rivals=[v.offer.target if v.offer.maker==focal else v.offer.maker]
                else:
                    for x in (a,prior):
                        if x.kind=="offer":
                            rivals.append(x.args[0])
                if not set(rivals)&eligible:
                    # A repriced eligible quote can change whether the inherited
                    # finish search runs or reorder the tiny RNG tie breaks on
                    # two equally valued, unmodified quotes. Count separately.
                    if b.last_winning_quote or shadow.last_winning_quote:
                        out["indirect_winning_quote"]+=1
                    else:
                        assert v.offer is None and a.kind==prior.kind=="offer"
                        base={x:q for q,x in shadow.offers(v)}
                        assert abs(base[a]-base[prior])<=.001
                        out["indirect_jitter"]+=1
                out["changed"]+=1
                out[f"change/{prior.kind}/{a.kind}"]+=1
                for s in set(rivals)&eligible:out[f"changed_target/{labels[s]}"]+=1
            elif not eligible:
                out["sparse_exact"]+=1
        sim.advance(a)
    raise ValueError("Audit game unfinished")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--boards",type=int,default=12)
    a=p.parse_args()
    c=json.loads((a.pages/"models/planning-robust-evolution-70.json").read_text())
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    graph=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    results={}
    with ProcessPoolExecutor(max_workers=4,initializer=init,initargs=(str(a.pages/"runtime"),c,graph)) as pool:
        for tune,mode in (("selective","quiet"),("extractive","responsive")):
            n=f"{tune}-{mode}"
            jobs=((make(c,tune,mode),14661000+i,s) for i in range(a.boards) for s in range(4))
            tally=Counter()
            for result in pool.map(audit,jobs,chunksize=2):tally.update(result)
            results[n]=dict(sorted(tally.items()))
    a.output.write_text(json.dumps(results,indent=2)+"\n")
    print(json.dumps(results,indent=2))

if __name__=="__main__":main()
