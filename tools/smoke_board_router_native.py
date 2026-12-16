"""Exercise both router arms through the real staged native Play interface."""
import argparse
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
from shutil import copy2,copytree
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("pages","stage","output"):p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    runtime=a.stage/"runtime"
    copytree(a.pages/"runtime",runtime)
    for f in ("planning_board_router.py","planning_build_horizon.py"):
        copy2(root/f,runtime)
    source=runtime/"browser_game.py"
    source.write_text(source.read_text().replace("from planning_winning_offer import policy",
                                                "from planning_board_router import policy"))
    champion=json.loads((a.pages/"models/planning-robust-evolution-70.json").read_text())
    pilot=json.loads((root/"experiments/challengers/200/challenger-200-build-horizon.json").read_text())["diagnostic_candidate"]
    sys.path.insert(0,str(runtime))
    bg=import_module("browser_game")
    Bot=import_module("weighted_bot").WeightedBot
    send=lambda **kw:json.loads(bg.run_request(json.dumps(kw)))
    counts=Counter()
    games=[]
    for i in range(16):
        seed=24257000+i
        human=i%4
        focal=(human+1)%4
        mode=i//8
        cfg={"architecture":"planning-board-router-v1","members":[champion,pilot],
             "router":dict(feature="city_supply",direction=("low","high")[mode],split=0)}
        model=a.stage/f"router-{mode}.json"
        model.write_text(json.dumps(cfg,separators=(",",":"),sort_keys=True)+"\n")
        assert model.stat().st_size<=8192
        ids=["weighted","planning"]
        ids.insert([x for x in range(4) if x!=human].index(focal),"router")
        state=send(op="start",seed=seed,humanSeat=human,opponents=ids,names=ids,
                   modelPaths={"router":str(model)})
        sim=bg._current.sim
        router=sim.bots[focal]
        assert type(router).__name__=="BoardRouter"
        h=Bot(seed*4+human,human,use_tracker=False)
        for _ in range(15000):
            for player in state["players"]:
                if player["id"]!=human:
                    assert player["resources"] is None and "devHand" not in player
            if state["winner"] is not None:
                assert router.selected==mode
                games.append(dict(seed=seed,human=human,router=focal,member=mode,winner=state["winner"],
                                  steps=len(sim.actions),config_bytes=model.stat().st_size))
                break
            if state["actor"]==human:
                v=sim.game.view()
                h.observe(v)
                move=h.choose(v)
                dynamic=move.kind in ("discard","offer","counter")
                index=v.actions.index(type(move)(move.kind) if dynamic else move)
                state=send(op="act",id=state["actions"][index]["id"],args=move.args if dynamic else None)
            else:
                actor=state["actor"]
                state=send(op="advance")
                if actor==focal:
                    assert router.selected==mode
                    counts[f"{mode}:{state['lastMove']['kind']}"]+=1
        else:
            raise RuntimeError("Unfinished staged Play game")
    assert len(games)==16
    a.output.write_text(json.dumps(dict(synthetic_thresholds_for_dispatch_only=True,games=games,actions=counts),
                                  indent=2,sort_keys=True)+"\n")

if __name__=="__main__":main()
