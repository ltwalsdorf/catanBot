import json
from pathlib import Path
import unittest
from planning_road_shield import ARCH,FEATURES,configure,extensions,policy,threats
from simulator import Action,COSTS,Game

def fixture(own,other):
    g=Game(310)
    g.phase="main";g.active=1;g.road_award=0
    for e in own:g.roads[e]=0
    for e in other:g.roads[e]=1
    for r,n in enumerate(COSTS["settlement"]):g.players[1].cards[r]=n;g.bank[r]-=n
    return g

class RoadShieldTests(unittest.TestCase):
    def test_exact_cut_removes_the_award_in_the_real_engine(self):
        base=(1,5,12,14,23)
        g=fixture(base,(13,))
        b,r=tuple(g.buildings),tuple(g.roads)
        self.assertEqual(g.longest_road(0),5)
        self.assertEqual(threats(b,r,0)[0],(1,1,0,0,2))
        self.assertIn(Action("settlement",(8,)),g.legal_actions())
        g.step(Action("settlement",(8,)))
        self.assertIsNone(g.road_award)
        self.assertEqual(g.longest_road(0),3)
        g.check_invariants()

    def test_redundant_extension_keeps_the_award_despite_cut(self):
        g=fixture((1,5,12,14,23,31,40),(13,))
        self.assertEqual(threats(tuple(g.buildings),tuple(g.roads),0)[0],(1,0,0,0,0))
        g.step(Action("settlement",(8,)))
        self.assertEqual(g.longest_road(0),5)
        self.assertEqual(g.road_award,0)

    def test_tie_preserves_the_award_but_two_roads_can_overtake(self):
        g=fixture((1,5,12,14,23),(42,51,59,65))
        b,r=tuple(g.buildings),tuple(g.roads)
        self.assertEqual(extensions(b,r,1),(5,6))
        self.assertEqual(threats(b,r,0)[0],(1,0,0,1,0))
        self.assertEqual(Game.award((5,5,0,0),5,0),0)
        self.assertEqual(Game.award((5,6,0,0),5,0),1)

    def test_a_junction_may_join_preexisting_paths(self):
        g=fixture((1,5,12,14,23),(42,51,65,66,69))
        b,r=tuple(g.buildings),tuple(g.roads)
        self.assertEqual(g.longest_road(1),3)
        self.assertGreaterEqual(extensions(b,r,1)[0],6)
        self.assertEqual(threats(b,r,0)[0],(1,0,1,0,0))

    def test_policy_factory_is_backward_compatible_and_config_bounded(self):
        control=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        self.assertEqual(type(policy(18,0,control)).__name__,"WinningOfferBot")
        data=dict(weights=[0.]*len(FEATURES),floor=.10)
        self.assertEqual(type(policy(18,0,{**control,"architecture":ARCH,"road_shield":data})).__name__,"RoadShieldBot")
        data["weights"][0]=float("nan")
        with self.assertRaises(ValueError):configure(data)

if __name__=="__main__":unittest.main()
