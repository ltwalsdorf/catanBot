from collections import Counter
import json
from pathlib import Path
from planning_v2 import LearnedPlanningBot, parameters
from run import Simulation
from tournament import tournament_bots
from weighted_bot import PLANNING_WEIGHTS, WeightedBot

seeds=(2091690,2091267,2091461,2091130,2091147)
p=parameters(json.loads(Path('experiments/planning-outcome-01.json').read_text())['parameters'])
def replay(seed, seat, learned):
    focal=LearnedPlanningBot(seed*4+seat,seat,p) if learned else WeightedBot(seed*4+seat,seat,PLANNING_WEIGHTS)
    sim=Simulation(seed,tournament_bots(seed,seat,focal),resource_observers=True)
    log=[]
    focal_count=Counter()
    while sim.game.winner is None and len(log)<2500:
        bot,view=sim.decision()
        action=bot.choose(view)
        d={"seat":view.seat,"turn":view.turn,"phase":view.phase,"action":[action.kind,action.args]}
        if view.seat==seat:
            d["legal"]=sorted({a.kind for a in view.actions})
            d["hand"]=view.hand
            if view.phase=="main": focal_count[action.kind]+=1
        log.append(d)
        sim.advance(action)
    return sim.game.winner,sim.game.score(seat,True),log,focal_count
out={}
for seed in seeds:
    rows=[]
    for seat in range(4):
        a,b=replay(seed,seat,True),replay(seed,seat,False)
        first=next(((x,y) for x,y in zip(a[2],b[2]) if x["action"]!=y["action"]),None)
        rows.append({"seat":seat,"learned_won":a[0]==seat,"frozen_won":b[0]==seat,"learned_points":a[1],"frozen_points":b[1],
                     "first_different_actions":first,"learned_main":dict(a[3]),"frozen_main":dict(b[3])})
    out[seed]=rows
    print(seed,[(r["learned_won"],r["frozen_won"],r["first_different_actions"][0]["phase"],
                [x["action"][0] for x in r["first_different_actions"]],r["learned_main"].get("buy",0),r["frozen_main"].get("buy",0)) for r in rows],flush=True)
Path('/tmp/catan-strong/trace.json').write_text(json.dumps(out,indent=1)+"\n")
