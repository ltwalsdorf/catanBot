"""Test the real native Play request interface with staged market-gated construction reserve runtime."""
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
    for name in ("planning_dense_value.py","planning_shared_reserve.py","planning_spend_frontier.py","planning_sequence_reserve.py","planning_market_reserve.py"):
        copy2(root/name,runtime)
    f=runtime/"browser_game.py"
    f.write_text(f.read_text().replace("from planning_winning_offer import policy",
                                       "from planning_market_reserve import policy"))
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
        seed=24757000+i
        human=i%4
        focal=(human+1)%4
        ids=["weighted","anchor"]
        ids.insert([x for x in range(4) if x!=human].index(focal),"fair")
        state=send(op="start",seed=seed,humanSeat=human,opponents=ids,names=ids,modelPaths={"fair":str(model),"anchor":str(a.pages/"models/planning-robust-evolution-70.json")})
        sim=bg._current.sim
        b=sim.bots[focal]
        assert type(b).__name__=="MarketReserveBot" and b.market_cut==cfg["market_reserve"]["cut"]
        h=Bot(seed*4+human,human,use_tracker=False)
        for _ in range(15000):
            for player in state["players"]:
                if player["id"]!=human:
                    assert player["resources"] is None and "devHand" not in player
            if state["winner"] is not None:
                games.append(dict(seed=seed,human=human,focal=focal,winner=state["winner"],steps=len(sim.actions)))
                break
            v=sim.game.view()
            if state["actor"]==human:
                h.observe(v)
                move=h.choose(v)
                dynamic=move.kind in ("discard","offer","counter")
                index=v.actions.index(type(move)(move.kind) if dynamic else move)
                state=send(op="act",id=state["actions"][index]["id"],args=move.args if dynamic else None)
            else:
                state=send(op="advance")
                if v.seat==focal and b.market_info:
                    before,after,prob=b.market_info
                    assert prob<=b.market_cut
                    counts["eligible"]+=1
                    if before!=after:
                        assert after in v.actions
                        assert not b.last_certificate and not b.last_winning_quote
                        counts["changed_spend"]+=1
                        counts[before.kind+"->"+after.kind]+=1
        else:
            raise RuntimeError("Unfinished staged Play game")
    assert len(games)==16
    a.output.write_text(json.dumps(dict(diagnostic_only=r["decision"]!="promote",games=games,
                                      config_bytes=model.stat().st_size,counts=counts),indent=2,sort_keys=True)+"\n")

if __name__=="__main__":main()
