"""Run the actual Play request interface with the staged native Python runtime."""
import argparse
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
import sys

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stage",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=12266000)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    model=r["candidate"] or {**r["incumbent_config"],"architecture":"planning-build-swap-v1",
                        "build_swap":{"heads":{},"floor":.05}}
    a.model.write_text(json.dumps(model,sort_keys=True,separators=(",",":"))+"\n")
    assert a.model.stat().st_size<=8192
    sys.path.insert(0,str(a.stage/"runtime"))
    bg=import_module("browser_game")
    def send(**what):return json.loads(bg.run_request(json.dumps(what)))
    tally=Counter();results=[]
    for human in range(4):
        seed=a.seed+human
        s=send(op="start",seed=seed,humanSeat=human,opponents=["reserve","weighted","planning"],
               names=["Build Swap","Weighted","Planning"],modelPaths={"reserve":str(a.model)})
        sim=bg._current.sim
        candidate=sim.bots[bg._current.bot_ids.index("reserve")]
        assert vars(candidate.policy)==model["parameters"]
        for key,component in (("snake",candidate.lookahead),("cards",candidate.cards),("monopoly",candidate.mono),("trade_premium",candidate.premium)):
            assert vars(component)==model[key]
        assert candidate.finish[-1]==model["commit_finish"]["budget"]
        assert type(candidate).__name__=="BuildSwapBot"
        assert candidate.max_pay==model["winning_offer"]["max_pay"]
        Bot=import_module("weighted_bot").WeightedBot
        h=Bot(seed*4+human,human,use_tracker=False)
        for _ in range(15000):
            for p in s["players"]:
                if p["id"]!=human:
                    assert p["resources"] is None and "devHand" not in p
            if s["winner"] is not None:
                results.append({"seed":seed,"human":human,"winner":s["winner"],"steps":len(sim.actions),"exposed":candidate.exposed})
                break
            if s["actor"]==human:
                v=sim.game.view()
                if hasattr(h,"observe"):h.observe(v)
                move=h.choose(v)
                index=v.actions.index(move if move.kind not in ("discard","offer","counter") else type(move)(move.kind))
                s=send(op="act",id=s["actions"][index]["id"],args=move.args if move.kind in ("discard","offer","counter") else None)
            else:
                bot=sim.bots[s["actor"]]
                s=send(op="advance")
                if bot is candidate:
                    tally[s["lastMove"]["kind"]]+=1
                    if candidate.last_swap:tally["build_swaps"]+=1
        else:raise AssertionError("Play game did not finish")
    a.output.write_text(json.dumps({"games":results,"model_bytes":a.model.stat().st_size,"candidate_actions":tally,"incumbent_fallback_only":r["candidate"] is None},indent=2)+"\n")

if __name__=="__main__":main()
