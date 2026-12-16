"""Run the actual Play request interface with the staged native Python runtime."""
import argparse
from collections import Counter
from copy import deepcopy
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
    p.add_argument("--seed",type=int,default=25153120)
    a=p.parse_args()
    r=json.loads(a.report.read_text())
    root=Path(__file__).resolve().parents[1]
    cfg=r.get("candidate") or r["diagnostic_candidate"]
    copytree(a.pages/"runtime",a.stage/"runtime")
    for f in ("planning_draft_city_reinvestment.py",):
        copy2(root/f,a.stage/"runtime")
    bg_file=a.stage/"runtime/browser_game.py"
    bg_file.write_text(bg_file.read_text().replace("from planning_winning_offer import policy",
                                                   "from planning_draft_city_reinvestment import policy"))
    a.model.write_text(json.dumps(cfg,sort_keys=True,separators=(",",":"))+"\n")
    assert a.model.stat().st_size<=8192
    sys.path.insert(0,str(a.stage/"runtime"))
    bg=import_module("browser_game")
    def send(**what):return json.loads(bg.run_request(json.dumps(what)))
    tally=Counter();results=[]
    for i in range(16):
        human=i%4
        seed=a.seed+i
        opponents=["weighted","planning"]
        candidate_seat=(human+1)%4
        opponents.insert([k for k in range(4) if k!=human].index(candidate_seat),"reserve")
        names={"reserve":"City Reinvestment","weighted":"Weighted","planning":"Planning"}
        s=send(op="start",seed=seed,humanSeat=human,opponents=opponents,
               names=[names[k] for k in opponents],modelPaths={"reserve":str(a.model)})
        sim=bg._current.sim
        assert bg._current.bot_ids.index("reserve")==candidate_seat
        candidate=sim.bots[candidate_seat]
        assert vars(candidate.policy)==cfg["parameters"]
        assert candidate.finish[-1]==cfg["commit_finish"]["budget"]
        assert candidate.max_pay==cfg["winning_offer"]["max_pay"]
        assert type(candidate).__module__=="planning_draft_city_reinvestment"
        for k,component in (("snake",candidate.lookahead),("cards",candidate.cards),("counteroffer",candidate.deal),
                            ("monopoly",candidate.mono),("trade_premium",candidate.premium),("trade_defense",candidate.trade_defense)):
            assert vars(component)==cfg[k]
        Bot=import_module("weighted_bot").WeightedBot
        h=Bot(seed*4+human,human,use_tracker=False)
        for _ in range(15000):
            for p in s["players"]:
                if p["id"]!=human:
                    assert p["resources"] is None and "devHand" not in p
            assert candidate.draft_city_reinvestment==(cfg["draft_city_reinvestment"]["upgrade"],cfg["draft_city_reinvestment"]["weight"])
            if s["winner"] is not None:
                results.append({"seed":seed,"human":human,"candidate":candidate_seat,"winner":s["winner"],"steps":len(sim.actions)})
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
                reference=None
                if bot is candidate:
                    _,view=sim.decision()
                    if view.phase=="setup_settlement" and sum(b is not None and b[0]==view.seat for b in view.buildings)==1:
                        shadow=deepcopy(candidate)
                        shadow.draft_city_reinvestment=(False,shadow.draft_city_reinvestment[1])
                        reference=shadow.choose(view)
                s=send(op="advance")
                assert len(sim.actions)==n+1
                chosen=sim.actions[-1]
                assert chosen in legal or (chosen.kind in ("offer","counter","discard") and type(chosen)(chosen.kind) in legal)
                if bot is candidate:
                    tally[s["lastMove"]["kind"]]+=1
                    if reference is not None:
                        tally["matched_menus"]+=1
                        if reference!=chosen:
                            assert reference.kind==chosen.kind=="settlement"
                            tally["changed_action"]+=1
                            tally[f"{reference.kind}->{chosen.kind}"]+=1
                    if candidate.draft_change:
                        anchor,final=candidate.draft_change
                        assert chosen==final and anchor in legal
                        assert not candidate.last_certificate and not candidate.cert_queue
                        tally["baseline_edits"]+=int(anchor!=final)
    assert len(results)==16
    assert tally["matched_menus"]==16
    a.output.write_text(json.dumps({"diagnostic_only":r.get("decision")!="promote","profile":cfg["draft_city_reinvestment"],"games":results,"model_bytes":a.model.stat().st_size,"candidate_actions":tally},indent=2)+"\n")

if __name__=="__main__":main()
