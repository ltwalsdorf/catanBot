"""Run the actual Play request interface with the staged native Python runtime."""
from pathlib import Path
from training import source as _RepoPath
import sys as _repo_sys
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[1]))
import training as _training
import argparse
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
from training import source
from shutil import copytree,copy2
import sys

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stage",type=Path,required=True)
    p.add_argument("--pages",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=30355300)
    p.add_argument("--module",choices=("planning_move_rank_stratified","planning_move_rank_short_proposal",
                                       "planning_move_rank_coverage"),
                   default="planning_move_rank_stratified")
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    cfg=r.get("candidate") or r["diagnostic_candidate"]
    copytree(a.pages/"runtime",a.stage/"runtime")
    dependencies={"planning_move_rank_stratified.py","planning_move_rank.py","planning_action_value.py",a.module+".py"}
    if a.module=="planning_move_rank_coverage":
        dependencies.add("planning_move_rank_short_proposal.py")
    for name in sorted(dependencies):
        copy2(source(name),a.stage/"runtime"/name)
    browser=a.stage/"runtime/browser_game.py"
    browser.write_text(browser.read_text().replace("from planning_winning_offer import policy",f"from {a.module} import policy"))
    a.model.write_text(json.dumps(cfg,sort_keys=True,separators=(",",":"))+"\n")
    assert a.model.stat().st_size<=8192
    sys.path.insert(0,str(a.stage/"runtime"))
    bg=import_module("browser_game")
    def send(**what):return json.loads(bg.run_request(json.dumps(what)))
    tally=Counter();results=[];total_edits=0
    for i in range(16):
        human=i%4
        seed=a.seed+i
        opponents=["weighted","planning"]
        candidate_seat=(human+1)%4
        opponents.insert([k for k in range(4) if k!=human].index(candidate_seat),"reserve")
        names={"reserve":"Move Rank","weighted":"Weighted","planning":"Planning"}
        s=send(op="start",seed=seed,humanSeat=human,opponents=opponents,
               names=[names[k] for k in opponents],modelPaths={"reserve":str(a.model)})
        sim=bg._current.sim
        assert bg._current.bot_ids.index("reserve")==candidate_seat
        candidate=sim.bots[candidate_seat]
        assert vars(candidate.policy)==cfg["parameters"]
        assert candidate.finish[-1]==cfg["commit_finish"]["budget"]
        assert candidate.max_pay==cfg["winning_offer"]["max_pay"]
        assert type(candidate).__module__==a.module
        for k,component in (("snake",candidate.lookahead),("cards",candidate.cards),("counteroffer",candidate.deal),
                            ("monopoly",candidate.mono),("trade_premium",candidate.premium),("trade_defense",candidate.trade_defense)):
            assert vars(component)==cfg[k]
        Bot=import_module("weighted_bot").WeightedBot
        h=Bot(seed*4+human,human,use_tracker=False)
        for _ in range(15000):
            for p in s["players"]:
                if p["id"]!=human:
                    assert p["resources"] is None and "devHand" not in p
            if s["winner"] is not None:
                results.append({"seed":seed,"human":human,"candidate":candidate_seat,"winner":s["winner"],"steps":len(sim.actions)})
                total_edits+=candidate.rank_changes
                break
            if s["actor"]==human:
                v=sim.game.view()
                if hasattr(h,"observe"):h.observe(v)
                move=h.choose(v)
                index=v.actions.index(move if move.kind not in ("discard","offer","counter") else type(move)(move.kind))
                s=send(op="act",id=s["actions"][index]["id"],args=move.args if move.kind in ("discard","offer","counter") else None)
            else:
                bot=sim.bots[s["actor"]]
                legal=tuple(sim.game.legal_actions())
                n=len(sim.actions)
                s=send(op="advance")
                assert len(sim.actions)==n+1
                chosen=sim.actions[-1]
                assert chosen in legal or (chosen.kind in ("offer","counter","discard") and type(chosen)(chosen.kind) in legal)
                if bot is candidate:
                    tally[s["lastMove"]["kind"]]+=1
    assert len(results)==16
    assert tally["road"]>0 and tally["settlement"]>0
    a.output.write_text(json.dumps({"diagnostic_only":r.get("decision")!="promote" or cfg!=r.get("candidate"),"rank_changes":total_edits,"architecture":cfg["architecture"],"parameters":cfg["parameters"],"games":results,"model_bytes":a.model.stat().st_size,"candidate_actions":tally},indent=2)+"\n")

if __name__=="__main__":main()
