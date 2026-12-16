"""Audit legal continuation changes and the unchanged exact-winning mechanism."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import json
from planning_turn_continuations import ARCH,STAGES,key,menu
from planning_winning_offer import WinningOfferBot
from run import Simulation
from simulator import Action
from train_turn_continuations import init
from train_discard_horizon import seats_for
import validate_strong as standard


def fixture(c):
    shapes=(("buy","end","buy"),("buy","end","bank"),("road","end","settlement"),
            ("road","end","road"),("city","end","buy"),("trade","buy","city"),
            ("bank","buy","city"),("bank","end","buy"),("settlement","end","buy"))
    return {**c,"architecture":ARCH,"continuations":{"table":{
        key(st,p,a,b):.045 for st in STAGES for p,a,b in shapes}}}


def independent(game, seat):
    for event in reversed(game.events):
        kind, data = event.kind, event.data
        if kind == "turn":
            return ""
        if kind == "trade" and (data[0].maker == seat or data[0].target == seat):
            return "trade"
        if kind == "build" and data[0] == seat and sum(data[3]) > 0:
            return data[1]
        if kind in ("bank_trade","buy","development") and data[0] == seat:
            return {"bank_trade":"bank"}.get(kind,kind)
    return ""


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
        if focal:
            assert b.continuation_recent==independent(g,f)
            out["verified_history"]+=1
        ref=deepcopy(b) if focal and (v.phase.startswith("setup") or len(s.actions)%13==0
                or (b.continuation_recent and v.phase=="main" and v.offer is None)) else None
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
                assert v.phase=="main" and v.offer is None and a.kind!=before.kind
                assert v.turn not in changed_turns
                changed_turns.add(v.turn)
                assert b.last_continuation==(independent(g,f),before,a)
                assert any(a==x for x,_ in menu(ref,v,before))
                out["changed"]+=1
                out[f"changed_seat_{f}"]+=1
                for m in (before,a):
                    shadow=deepcopy(g);shadow.validate(m);shadow.step(m);shadow.check_invariants()
                out["checked_legal_branches"]+=2
        if focal and b.last_continuation:
            assert ref is not None and before!=a
        s.advance(a)
    raise RuntimeError("Unfinished continuation audit")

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
    out={"diagnostic_only":picked is None,"audit_config":cfg["continuations"]}
    with ProcessPoolExecutor(max_workers=5,initializer=init,initargs=(str(a.pages/"runtime"),c,g)) as pool:
        for strict in (False,True):
            total=Counter()
            jobs=((15361000+500*strict+i,f,strict,cfg) for i in range(a.boards) for f in range(4))
            for z in pool.map(probe,jobs,chunksize=2):total.update(z)
            out["strict" if strict else "mixed"]=dict(total)
    assert sum(out[k].get("changed",0) for k in ("mixed","strict"))>0
    a.output.write_text(json.dumps(out,indent=2)+"\n")
    print(out,flush=True)

if __name__=="__main__":main()
