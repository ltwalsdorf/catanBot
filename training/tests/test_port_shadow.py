from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from planning_port_shadow import PortShadowBot,configure,deficit,liquid_progress
from planning_winning_offer import WinningOfferBot
from simulator import COSTS

W=(1,)*5
R=(2,4,4,4,4)
B=(3,)*5
GOOD=dict(blend=.55,scarcity=.15,expense=.38,depth=2,all_rates=False,allow_robber=False)

class PortShadowTests(TestCase):
    def test_reserve_goal_payment_and_no_double_spend(self):
        c=COSTS["city"]
        # Two missing ore. Two wool of a type without a port can't substitute;
        # and two surplus wood can buy one ore, not both.
        self.assertEqual(deficit((0,0,2,2,1),c,B,W,R,.4,2,False),2)
        self.assertAlmostEqual(deficit((2,0,0,2,1),c,B,W,R,.4,2,False),1.295)
        self.assertAlmostEqual(deficit((4,0,0,2,1),c,B,W,R,.4,2,False),.590)
        self.assertEqual(deficit((2,0,0,2,1),c,(3,3,3,3,0),W,R,.4,2,False),2)
        # Two wood already needed for the same goal aren't surplus.
        need=(2,1,0,0,0)
        self.assertEqual(deficit((2,0,0,0,0),need,B,W,R,.4,2,False),1.)

    def test_full_ordinary_bank_only_when_enabled(self):
        c=COSTS["city"]
        h=(0,0,4,2,2)
        self.assertEqual(deficit(h,c,B,W,R,.4,1,False),1)
        self.assertLess(deficit(h,c,B,W,R,.4,1,True),1)
        funded=(0,0,0,2,3)
        self.assertGreater(liquid_progress(funded,(("city",5),),B,W,R,.4,1,True),
            liquid_progress(h,(("city",5),),B,W,R,.4,1,True))

    def test_invalid_config_and_late_fallback(self):
        for update in (dict(depth=True),dict(blend=1.2),dict(scarcity=float("nan")),dict(all_rates=1)):
            with self.assertRaises(ValueError):configure({**GOOD,**update})
        b=object.__new__(PortShadowBot)
        b.port_shadow=configure(GOOD)
        b.shadow_off=False
        v=SimpleNamespace(seat=0,scores=(7,9,4,3),phase="main")
        with patch.object(WinningOfferBot,"build_progress",return_value=.5):
            self.assertEqual(b.build_progress(v,(0,)*5),.5)
