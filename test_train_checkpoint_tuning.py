import unittest
from copy import deepcopy
from simulator import Action,Game,bundle
from planning_trade_defense import DefenseBot
from train_checkpoint_tuning import variants,policy
from test_planning_trade_defense import RELEASE,nine


def released():
    return {"experiment":"old-report","trade_defense":{
         "loss":14,"own_build":0,"opponent":0,"immediate_threat":0,"reserve":0},**{
         k:deepcopy(v) for k,v in RELEASE.items() if k!="trade_defense"
    }}


class CheckpointTest(unittest.TestCase):
    def test_each_variant_valid_distinct_and_does_not_mutate_parent(self):
        parent=released()
        before=deepcopy(parent)
        configs=variants(parent)
        self.assertEqual(len(configs),22)
        self.assertEqual(len({n for n,c in configs}),len(configs))
        for _,cfg in configs:
            self.assertNotIn("experiment",cfg)
            self.assertEqual(cfg["trade_defense"],before["trade_defense"])
            self.assertEqual(cfg["cards"],before["cards"])
            self.assertEqual(cfg["monopoly"],before["monopoly"])
            self.assertIsInstance(policy(7,0,cfg),DefenseBot)
        self.assertEqual(parent,before)

    def test_every_variant_still_allows_real_winning_net_payment_on_own_turn(self):
        for name,cfg in variants(released()):
            with self.subTest(name=name):
                g=Game(411); g.phase="main"; nine(g,0)
                g.transfer(None,0,bundle([0,0,3,3,4,4]))
                g.transfer(None,1,bundle([2,4]))
                g.step(Action("offer",(1,bundle([0]),bundle([2]))))
                g.step(Action("counter",(0,bundle([4]),bundle([0,0]))))
                b=policy(14,0,cfg)
                b.tracker=None
                self.assertEqual(b.choose(g.view()),Action("accept"))
                g.step(b.choose(g.view()))
                self.assertEqual(b.choose(g.view()),Action("confirm"))
                g.step(b.choose(g.view()))
                city=next(x for x in g.legal_actions() if x.kind=="city")
                g.step(city)
                self.assertEqual(g.winner,0)

if __name__=="__main__":unittest.main()
