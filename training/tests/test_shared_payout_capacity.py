import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from planning_shared_payout_capacity import ARCH,adjustment,pays,policy,settings,stock_scenarios
from simulator import Action

class SharedPayoutCapacityTests(TestCase):
    def test_single_recipient_partial_payment_and_shared_cancellation(self):
        self.assertEqual(pays(2,(4,0,0,0)), (2,0,0,0))
        self.assertEqual(pays(2,(2,1,0,0)), (0,0,0,0))
        self.assertEqual(pays(3,(2,1,0,0)), (2,1,0,0))

    def test_counterfactual_joint_payment_and_stock(self):
        v=SimpleNamespace(seat=0,phase="main",bank=(3,)*5,scores=(5,8,3,3),
                          board=SimpleNamespace(numbers=(6,),resources=(0,)),
                          buildings=(),robber=1)
        a=Action("city",(0,))
        actual=stock_scenarios(v,a.kind,3)
        self.assertEqual(actual[-1],(5,.55)) # two wheat paid from hand
        rows=[[(0,0,0,0) for _ in range(13)] for _ in range(5)]
        rows[0][6]=(1,2,0,0)
        with (patch("planning_shared_payout_capacity.table",return_value=rows),
              patch("planning_shared_payout_capacity.TOUCHES",((0,),)),
              patch("planning_shared_payout_capacity.stock_scenarios",return_value=((3,1.),))):
            self.assertAlmostEqual(adjustment(v,a,False),-10/36)
            self.assertAlmostEqual(adjustment(v,a,True),(-2+2*.74)*5/36)

    def test_winning_score_and_trade_scores_unchanged(self):
        c=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        cfg={**c,"architecture":ARCH,"shared_payout":{"rival_externality":True,"weight":4}}
        b=policy(1,0,cfg)
        v=SimpleNamespace(seat=0,phase="main",offer=None,scores=(4,4,3,5))
        with patch("planning_shared_payout_capacity.WinningOfferBot.score",return_value=1000.):
            self.assertEqual(b.score(v,Action("city",(1,))),1000)
        with patch("planning_shared_payout_capacity.WinningOfferBot.score",return_value=8.):
            self.assertEqual(b.score(v,Action("offer")),8)
        self.assertEqual(b.evaluations,0)
        with self.assertRaises(ValueError):settings({"rival_externality":True,"weight":float("nan")})
