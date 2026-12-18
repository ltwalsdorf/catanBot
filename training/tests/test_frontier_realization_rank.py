import unittest
import training
import train_frontier_realization_rank as t


class FrontierRankTest(unittest.TestCase):
    def test_rival_blocking_excludes_own_city_and_adjacent_own_settlement(self):
        adjacent=t.NEIGHBORS[0][0]
        b=[None]*len(t.NEIGHBORS)
        b[0]=(0,2)
        self.assertEqual(t.rival_blocks(b,[0],0),0)
        b[0]=None
        b[adjacent]=(0,1)
        self.assertEqual(t.rival_blocks(b,[0],0),0)
        b[adjacent]=(1,1)
        self.assertEqual(t.rival_blocks(b,[0],0),1)

    def test_build_now_counts_even_when_not_fundable_next_turn(self):
        self.assertEqual(t.target({"built":True,"funded":None}),1)
        self.assertEqual(t.target({"built":False,"funded":1}),1)
        self.assertEqual(t.target({"built":False,"funded":0}),0)

    def test_signed_prediction_keeps_original_without_enough_gain(self):
        m=dict(scale=[1.],coef=[.01])
        self.assertEqual(t.select(dict(x=[1.],anchor=0),m),0)
        self.assertEqual(t.select(dict(x=[1.],anchor=1),m),1)
        m["coef"]=[.5]
        self.assertEqual(t.select(dict(x=[1.],anchor=0),m),1)
        self.assertEqual(t.select(dict(x=[-1.],anchor=1),m),0)
