import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from planning_goal_quote import ARCH,FEATURES,configure,menu,policy
from planning_winning_offer import policy as baseline
from run import Simulation
from simulator import Action,bundle

C=json.loads((Path(__file__).resolve().parents[2]/"docs/models/planning-robust-evolution-70.json").read_text())

class GoalQuoteTests(TestCase):
    def test_only_one_requested_card_changes_and_goal_funded(self):
        g=Action("buy")
        p,give,take=1,bundle([0]),bundle([1])
        a=Action("offer",(p,give,take))
        v=SimpleNamespace(phase="main",offer=None,turn=4,seat=0,hand=bundle([0,2,3]),
                          scores=(4,4,4,8),actions=(Action("offer"),),
                          hand_sizes=(3,5,5,5),development_remaining=2)
        b=SimpleNamespace(last_certificate=(),last_winning_quote=(),own_value=lambda *x:1.)
        def stats(bot,view,seat,payment,options,c):
            return {t:(.42,.16,.05,1.,0,.30) for t in options}
        with patch("planning_goal_quote.objective",return_value=g), \
             patch("planning_goal_quote.risk_rows",side_effect=stats):
            goal,other,bank,feat=menu(b,v,a,-1,False)
            self.assertEqual((goal,other,bank),(g,Action("offer",(p,give,bundle([4]))),None))
            self.assertEqual(len(feat),len(FEATURES))
            self.assertEqual(menu(b,v,a,4,False),())
            self.assertEqual(menu(b,v,a,-1,True),())
            self.assertEqual(menu(b,v,Action("offer",(p,give,bundle([1,2]))),-1,False),())
            b.last_winning_quote=(a,)
            self.assertEqual(menu(b,v,a,-1,False),())

    def test_empty_checkpoint_matches_parent(self):
        with self.assertRaises(ValueError):
            configure({"weights":[0.]*len(FEATURES),"floor":True})
        cfg={**C,"architecture":ARCH,"goal_quote":{"weights":[0.]*len(FEATURES),"floor":.02}}
        seed=15567516
        sims=[Simulation(seed,[p(seed*4+s,s,c) for s in range(4)],resource_observers=True)
              for p,c in ((policy,cfg),(baseline,C))]
        for _ in range(20000):
            left,right=(b.choose(v) for b,v in [g.decision() for g in sims])
            self.assertEqual(left,right)
            for s in sims:
                s.advance(left)
            if sims[0].game.winner is not None:
                self.assertEqual(sims[0].game.winner,sims[1].game.winner)
                return
        self.fail("Unfinished identity game")
