from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from planning_piece_liquidity import raw_frontier,settings,transition,value

class PieceLiquidityTests(TestCase):
    def test_stock_and_frontier_both_limit_potential(self):
        b=((0,1),)*5+((1,1),None)
        freed=b[:4]+((0,2),)+b[5:]
        with patch("planning_piece_liquidity.raw_frontier",return_value=(0,0)):
            no_options=value(freed,(),0,True)
        with patch("planning_piece_liquidity.raw_frontier",return_value=(1,2)):
            self.assertEqual(value(b,(),0,True),0.)
            self.assertGreater(value(freed,(),0,True),no_options)

    def test_rival_junction_blocks_extension(self):
        b=(None,(1,1),None)
        with (patch("planning_piece_liquidity.EDGES",((0,1),(1,2))),
              patch("planning_piece_liquidity.INCIDENT",((0,),(0,1),(1,))),
              patch("planning_piece_liquidity.settlement_site_open", side_effect=lambda b,i:b[i] is None)):
            raw_frontier.cache_clear()
            self.assertEqual(raw_frontier(b,(0,None),0),(1,0))
            self.assertEqual(raw_frontier((None,)*3,(0,None),0),(2,1))
            raw_frontier.cache_clear()

    def test_transition_and_config(self):
        b=((0,1),None);r=(None,)
        self.assertEqual(transition(b,r,0,SimpleNamespace(kind="city",args=(0,))),(((0,2),None),r))
        self.assertEqual(transition(b,r,0,SimpleNamespace(kind="road",args=(0,))),(b,(0,)))
        self.assertEqual(settings({"linked":True,"weight":2.7}),(True,2.7))
        with self.assertRaises(ValueError):
            settings({"linked":1,"weight":2.7})
