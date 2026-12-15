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
    p.add_argument("--seed",type=int,default=24854000)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    cfgs=r["configurations"]
    model_bytes={}
    sys.path.insert(0,str(a.stage/"runtime"))
    bg=import_module("browser_game")
    def send(**what):return json.loads(bg.run_request(json.dumps(what)))
    tally=Counter();results=[]
    for index, (bits,human) in enumerate((b,h) for b in ("001","010","101","110") for h in range(4)):
        seed=a.seed+index
        cfg=cfgs[bits]
        a.model.write_text(json.dumps(cfg,sort_keys=True,separators=(",",":"))+"\n")
        model_bytes[bits]=a.model.stat().st_size
        assert model_bytes[bits]<=8192
        s=send(op="start",seed=seed,humanSeat=human,opponents=["reserve","weighted","planning"],
               names=["Historical Crossover","Weighted","Planning"],modelPaths={"reserve":str(a.model)})
        sim=bg._current.sim
        candidate=sim.bots[bg._current.bot_ids.index("reserve")]
        assert vars(candidate.policy)==cfg["parameters"]
        assert candidate.finish[-1]==cfg["commit_finish"]["budget"]
        assert candidate.max_pay==cfg["winning_offer"]["max_pay"]
        for key,component in (("snake",candidate.lookahead),("cards",candidate.cards),("monopoly",candidate.mono),
                              ("trade_premium",candidate.premium),("counteroffer",candidate.deal),
                              ("trade_defense",candidate.trade_defense)):
            assert vars(component)==cfg[key]
        Bot=import_module("weighted_bot").WeightedBot
        h=Bot(seed*4+human,human,use_tracker=False)
        for _ in range(15000):
            for p in s["players"]:
                if p["id"]!=human:
                    assert p["resources"] is None and "devHand" not in p
            if s["winner"] is not None:
                results.append({"seed":seed,"human":human,"mask":bits,"winner":s["winner"],"steps":len(sim.actions)})
                break
            if s["actor"]==human:
                v=sim.game.view()
                if hasattr(h,"observe"):h.observe(v)
                move=h.choose(v)
                index=v.actions.index(move if move.kind not in ("discard","offer","counter") else type(move)(move.kind))
                s=send(op="act",id=s["actions"][index]["id"],args=move.args if move.kind in ("discard","offer","counter") else None)
            else:
                bot=sim.bots[s["actor"]]
                actor=s["actor"]
                legal=tuple(sim.game.legal_actions())
                move_index=len(sim.actions)
                s=send(op="advance")
                assert len(sim.actions)==move_index+1
                actual=sim.actions[-1]
                assert actual in legal or (actual.kind in ("offer","counter","discard") and type(actual)(actual.kind) in legal)
                if bot is candidate:
                    assert actor!=human
                    tally[s["lastMove"]["kind"]]+=1
        else:raise AssertionError("Play game did not finish")
    a.output.write_text(json.dumps({"diagnostic_only":True,"games":results,"model_bytes":model_bytes,"candidate_actions":tally},indent=2)+"\n")

if __name__=="__main__":main()
