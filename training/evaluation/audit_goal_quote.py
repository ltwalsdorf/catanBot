"""Audit legal conversion quote changes and the unchanged exact-winning mechanism."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import json
from planning_goal_quote import ARCH,FEATURES,menu
from planning_winning_offer import WinningOfferBot
from run import Simulation
from simulator import Action,covers
from train_goal_quote import init
from train_discard_horizon import seats_for
import validate_strong as standard


def fixture(c):
    # Diagnostic only: always use an eligible conversion.
    weights=[.20 if k=="bias" else 0. for k in FEATURES]
    return {**c,"architecture":ARCH,"goal_quote":{"weights":weights,"floor":.02}}


def probe(job):
    seed,f,strict,cfg=job
    s=Simulation(seed,seats_for(cfg,seed,f,standard.ORDERS[seed%6],strict),resource_observers=True)
    out=Counter()
    changed_turns=set()
    for _ in range(20000):
        g=s.game
        if g.winner is not None:
            out.update(games=1,wins=int(g.winner==f))
            return out
        b,v=s.decision()
        focal=v.seat==f
        pending=b.cert_queue[0] if focal and b.cert_queue and b.cert_turn==v.turn and b.cert_queue[0] in v.actions and v.offer is None else None
        before_offer=b.last_offer if focal else None
        queued=bool(b.cert_queue) if focal else False
        ref=deepcopy(b) if focal and (v.phase=="main" or len(s.actions)%13==0) else None
        a=b.choose(v)
        if pending:
            assert a==pending
            out["protected_suffix"]+=1
        if focal and b.last_certificate:
            shadow=deepcopy(g);rng=shadow.rng.getstate()
            for m in b.last_certificate:
                assert shadow.actor==f and shadow.active==f and shadow.winner is None
                shadow.validate(m);shadow.step(m);shadow.check_invariants()
            assert shadow.winner==f and shadow.rng.getstate()==rng
            out["verified_proofs"]+=1
        if focal and b.last_winning_quote:
            shadow=deepcopy(g);shadow.step(a)
            if Action("accept") in shadow.legal_actions():
                shadow.step(Action("accept"));shadow.step(Action("confirm"))
                rng=shadow.rng.getstate()
                for m in b.last_winning_quote[1]:
                    shadow.validate(m);shadow.step(m);shadow.check_invariants()
                assert shadow.winner==f and shadow.rng.getstate()==rng
                out["verified_after_legal_accept"]+=1
        if ref is not None:
            before=WinningOfferBot.choose(ref,v)
            out["matched"]+=1
            if a!=before:
                assert not pending and not b.last_certificate and not b.last_winning_quote
                assert v.phase=="main" and v.offer is None and a.kind==before.kind=="offer"
                assert v.turn not in changed_turns and before_offer!=v.turn==b.last_offer
                changed_turns.add(v.turn)
                trg,give,take=before.args
                other,paid,got=a.args
                assert other==trg and paid==give and covers(v.hand,paid)
                assert sum(got)==sum(take)==sum(give)
                assert sum(abs(x-y) for x,y in zip(got,take))==2
                goal,conversion,bank,_=menu(ref,v,before,before_offer,queued)
                assert (before,a,goal)==b.last_goal_quote and conversion==a
                out["changed"]+=1
                out[f"changed_seat_{f}"]+=1
                for move in (before,a,bank):
                    if move is None:continue
                    shadow=deepcopy(g);shadow.validate(move);shadow.step(move);shadow.check_invariants()
                    out["checked_legal_branches"]+=1
                    if move==a and Action("accept") in shadow.legal_actions():
                        shadow.step(Action("accept"));shadow.step(Action("confirm"))
                        assert goal in shadow.legal_actions()
                        out["funded_after_possible_confirmation"]+=1
                    if move==bank:
                        assert goal in shadow.legal_actions()
                        out["exact_maritime_goal"]+=1
        if focal and b.last_goal_quote:
            assert ref is not None and before!=a
        s.advance(a)
    raise RuntimeError("Unfinished conversion quote audit")

def main():
    p=ArgumentParser(description=__doc__)
    for k in ("pages","report","output"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--boards",type=int,default=25)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    c=r["incumbent_config"]
    roster={x["id"]:x for x in json.loads((a.pages/"bots.json").read_text())}
    g=(a.pages/roster["graph-imitation"]["path"]).read_bytes()
    picked=r.get("candidate")
    cfg=picked or fixture(c)
    out={"diagnostic_only":picked is None,"audit_config":cfg["goal_quote"]}
    with ProcessPoolExecutor(max_workers=5,initializer=init,initargs=(str(a.pages/"runtime"),c,g)) as pool:
        for strict in (False,True):
            total=Counter()
            jobs=((15561000+500*strict+i,f,strict,cfg) for i in range(a.boards) for f in range(4))
            for z in pool.map(probe,jobs,chunksize=2):total.update(z)
            out["strict" if strict else "mixed"]=dict(total)
    assert sum(out[k].get("changed",0) for k in ("mixed","strict"))>0
    a.output.write_text(json.dumps(out,indent=2)+"\n")
    print(out,flush=True)

if __name__=="__main__":main()
