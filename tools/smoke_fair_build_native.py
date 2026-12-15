"""Test the real native Play request interface with staged fair-build runtime."""
import argparse
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
from shutil import copy2,copytree
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("pages","stage","report","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    runtime=a.stage/"runtime"
    copytree(a.pages/"runtime",runtime)
    copy2(root/"planning_fair_build.py",runtime)
    f=runtime/"browser_game.py"
    f.write_text(f.read_text().replace("from planning_winning_offer import policy",
                                       "from planning_fair_build import policy"))
    r=json.loads(a.report.read_text())
    cfg=r.get("candidate") or r["diagnostic_candidate"]
    model=a.stage/"fair.json"
    model.write_text(json.dumps(cfg,sort_keys=True,separators=(",",":"))+"\n")
    assert model.stat().st_size<8192
    sys.path.insert(0,str(runtime))
    bg=import_module("browser_game")
    Bot=import_module("weighted_bot").WeightedBot
    send=lambda **kw:json.loads(bg.run_request(json.dumps(kw)))
    counts=Counter()
    games=[]
    for i in range(16):
        seed=24357000+i
        human=i%4
        focal=(human+1)%4
        ids=["weighted","planning"]
        ids.insert([x for x in range(4) if x!=human].index(focal),"fair")
        state=send(op="start",seed=seed,humanSeat=human,opponents=ids,names=ids,modelPaths={"fair":str(model)})
        sim=bg._current.sim
        b=sim.bots[focal]
        assert type(b).__name__=="FairBuildBot" and b.cap==cfg["fair_build_cap"]
        h=Bot(seed*4+human,human,use_tracker=False)
        pending=None
        for _ in range(15000):
            for player in state["players"]:
                if player["id"]!=human:
                    assert player["resources"] is None and "devHand" not in player
            if state["winner"] is not None:
                games.append(dict(seed=seed,human=human,focal=focal,winner=state["winner"],steps=len(sim.actions)))
                break
            v=sim.game.view()
            event_start=len(sim.game.events)
            if state["actor"]==human:
                h.observe(v)
                move=h.choose(v)
                dynamic=move.kind in ("discard","offer","counter")
                index=v.actions.index(type(move)(move.kind) if dynamic else move)
                state=send(op="act",id=state["actions"][index]["id"],args=move.args if dynamic else None)
            else:
                state=send(op="advance")
                if v.seat==focal and b.fair_build_info:
                    before,after,_,risk=b.fair_build_info
                    counts["eligible"]+=1
                    if before!=after:
                        assert after.kind=="accept" and after in v.actions and v.offer.target==focal
                        assert risk is not None and risk<=b.cap
                        assert not b.last_certificate and not b.last_winning_quote
                        pending=v.offer
                        counts["edited_reply"]+=1
            for e in sim.game.events[event_start:]:
                if pending and e.kind=="trade" and e.data[0]==pending:
                    counts["confirmed_edit"]+=1
                    pending=None
                if pending and e.kind=="cancel":
                    counts["canceled_edit"]+=1
                    pending=None
        else:
            raise RuntimeError("Unfinished staged Play game")
    assert len(games)==16
    a.output.write_text(json.dumps(dict(diagnostic_only=r["decision"]!="promote",games=games,
                                      config_bytes=model.stat().st_size,counts=counts),indent=2,sort_keys=True)+"\n")

if __name__=="__main__":main()
