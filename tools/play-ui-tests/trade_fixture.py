"""Emit legal browser-game states and accepted trade transitions for Play tests."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"docs"/"runtime"))
from browser_game import BrowserGame
from simulator import Action, Offer

def make(phase='main', low=False, counter=False):
    b=BrowserGame(23549,["scripted"]*3,["Ada","Ben","Cy"],{})
    g=b.game
    g.phase=phase
    g.turn=0
    g.active=0
    p=next(p for p in g.board.ports if p[2]==0)
    g.buildings[p[0]]=(0,1)
    g.players[0].cards=[1,1,1,1,1] if low else [3,5,1,1,1]
    g.players[1].cards=[0,0,0,0,1]
    g.bank=[19-sum(s.cards[i] for s in g.players) for i in range(5)]
    if counter:
        g.turn=1;g.active=1
        g.offer=Offer(1,0,(0,0,0,0,1),(0,1,0,0,0))
    g.check_invariants()
    return b
def outcome(b,action,args=None):
    s=b.snapshot()
    candidates=[x for x in s["actions"] if x['kind']==action.kind]
    a=next(x for x in candidates if action.kind!="bank" or x['give']=="wood" and x['take']=="ore")
    b.act(a['id'],args)
    return {'id':a['id'], 'args':args, 'result':b.snapshot()}
player_args=[None,[1,1,0,0,0],[0,0,0,0,2]]
counter_args=[1,[0,0,1,0,0],[0,0,0,0,1]]

state=make().snapshot()
bank=outcome(make(),Action("bank",(0,4)))
player=outcome(make(),Action("offer"),player_args)
counter=outcome(make(counter=True),Action("counter"),counter_args)
assert bank['result']['players'][0]['resources']['wood']==1 and bank['result']['players'][0]['resources']['ore']==2
assert player['result']['offer']['give']['brick']==1 and player['result']['offer']['take']['ore']==2
print(json.dumps({'main':state,'roll':make('roll').snapshot(),'low':make(low=True).snapshot(),
                  'counter':make(counter=True).snapshot(),'bank':bank,'player':player,'counterAct':counter}))
