import json
from pathlib import Path
import unittest
from planning_certified_finish import initial
from planning_graph_afterstate import ARCH,DIM,WIDTH,after,configure,dist,policy,value,vector
from simulator import Action,Game,bundle

def noop():
    return dict(center=[0.]*DIM,scale=[1.]*DIM,hidden=[[0.]*DIM for _ in range(WIDTH)],
                bias=[0.]*WIDTH,terminal=[0.]*WIDTH,floor=.08)

class GraphAfterstateTests(unittest.TestCase):
    def test_graph_obeys_enemy_edges_and_blocking_buildings(self):
        g=Game(38);g.roads[0]=0
        b,r=tuple(g.buildings),tuple(g.roads)
        self.assertEqual(dist(b,r,0)[8],2)
        g.roads[5]=1 # closes 3 -> 8
        self.assertNotIn(8,dist(b,tuple(g.roads),0))
        g.roads[5]=None;g.buildings[3]=(1,1)
        self.assertNotIn(8,dist(tuple(g.buildings),r,0))

    def test_counterparty_hand_is_not_used_for_the_legal_confirm_afterstate(self):
        g=Game(20);g.phase="main"
        wood,brick=bundle([0]),bundle([1])
        g.transfer(None,0,wood);g.transfer(None,1,brick)
        g.step(Action("offer",(1,wood,brick)));g.step(Action("accept"))
        v=g.view()
        z=after(v,initial(v),Action("confirm"))
        self.assertEqual(z.hand,brick)
        self.assertEqual(z.bank,v.bank)
        x=vector(v,initial(v),Action("confirm"))
        self.assertEqual(len(x),DIM)
        g.step(Action("confirm"))
        self.assertEqual(z.hand,tuple(g.players[0].cards))
        self.assertEqual(z.bank,tuple(g.bank))

    def test_buy_projection_does_not_peek(self):
        g=Game(23);g.phase="main"
        g.transfer(None,0,(0,0,1,1,1))
        v=g.view();z=after(v,initial(v),Action("buy"))
        g.deck[-1]="point"
        x=vector(v,initial(v),Action("buy"))
        g.deck[-1]="knight"
        self.assertEqual(x,vector(g.view(),initial(v),Action("buy")))
        g.step(Action("buy"))
        self.assertEqual(z.hand,tuple(g.players[0].cards))
        self.assertEqual(z.bank,tuple(g.bank))

    def test_zero_head_does_not_change_legacy_and_bad_shapes_rejected(self):
        c=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        self.assertEqual(type(policy(17,0,c)).__name__,"WinningOfferBot")
        d=noop()
        self.assertEqual(value(configure(d),[.4]*DIM),0.)
        self.assertEqual(type(policy(17,0,{**c,"architecture":ARCH,"graph_afterstate":d})).__name__,"GraphAfterstateBot")
        d["hidden"][2].pop()
        with self.assertRaises(ValueError):configure(d)

if __name__=="__main__":unittest.main()
