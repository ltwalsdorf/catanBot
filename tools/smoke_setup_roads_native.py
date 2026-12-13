"""Run the actual Play request interface with the staged native Python runtime."""
import argparse
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
from shutil import copy2, copytree
import sys

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stage",type=Path,required=True)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=14766000)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    root=Path(__file__).resolve().parents[1]
    cfg=r["candidate"] or {**r["incumbent_config"],"architecture":"planning-setup-roads-v1",
             "setup_roads":{"mode":"competition","weight":1.75,"floor":.5,"margin":.07}}
    copytree(a.pages/"runtime",a.stage/"runtime")
    copy2(root/"planning_setup_roads.py",a.stage/"runtime")
    for dep in ("planning_road_frontier.py","planning_opening_denial.py"):
        copy2(root/dep,a.stage/"runtime")
    bg_file=a.stage/"runtime/browser_game.py"
    bg_file.write_text(bg_file.read_text().replace("from planning_winning_offer import policy",
                                                   "from planning_setup_roads import policy"))
    a.model.write_text(json.dumps(cfg,sort_keys=True,separators=(",",":"))+"\n")
    assert a.model.stat().st_size<=8192
    sys.path.insert(0,str(a.stage/"runtime"))
    bg=import_module("browser_game")
    def send(**what):return json.loads(bg.run_request(json.dumps(what)))
    tally=Counter();results=[]
    for human in range(4):
        seed=a.seed+human
        s=send(op="start",seed=seed,humanSeat=human,opponents=["reserve","weighted","planning"],
               names=["Setup Roads","Weighted","Planning"],modelPaths={"reserve":str(a.model)})
        sim=bg._current.sim
        candidate=sim.bots[bg._current.bot_ids.index("reserve")]
        assert vars(candidate.policy)==cfg["parameters"]
        assert candidate.finish[-1]==cfg["commit_finish"]["budget"]
        assert candidate.max_pay==cfg["winning_offer"]["max_pay"]
        assert type(candidate).__module__=="planning_setup_roads"
        for k,component in (("snake",candidate.lookahead),("cards",candidate.cards),("counteroffer",candidate.deal),
                            ("monopoly",candidate.mono),("trade_premium",candidate.premium),("trade_defense",candidate.trade_defense)):
            assert vars(component)==cfg[k]
        Bot=import_module("weighted_bot").WeightedBot
        h=Bot(seed*4+human,human,use_tracker=False)
        for _ in range(15000):
            for p in s["players"]:
                if p["id"]!=human:
                    assert p["resources"] is None and "devHand" not in p
            assert candidate.setup_roads[0]==cfg["setup_roads"]["mode"]
            if s["winner"] is not None:
                results.append({"seed":seed,"human":human,"winner":s["winner"],"steps":len(sim.actions)})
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
        else:raise AssertionError("Play game did not finish")
    a.output.write_text(json.dumps({"diagnostic_only":r["candidate"] is None,"games":results,"model_bytes":a.model.stat().st_size,"candidate_actions":tally},indent=2)+"\n")

if __name__=="__main__":main()
