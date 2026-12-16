import json
import unittest
from dataclasses import replace
from unittest.mock import patch
from planning_action_value import FEATURES,context,features,policy,proposals,read_value
from planning_trade_defense import DefenseBot
from simulator import Action,Game,bundle
from test_planning_trade_defense import RELEASE,nine


def candidate(name="end:intercept",weight=1.):
    w=[0.]*len(FEATURES);w[FEATURES.index(name)]=weight
    c=RELEASE|{"architecture":"planning-action-value-v1",
              "trade_defense":{"loss":14.,"own_build":0.,"opponent":0.,"immediate_threat":0.,"reserve":0.},
              "action_value":{"weights":w,"floor":.04}}
    b=policy(31,0,c);b.tracker=None
    return b,c


def quote():
    g=Game(44);g.phase="main";g.buildings[0]=(0,1)
    g.transfer(None,0,bundle([2,3,3,4,4,4]))
    return g


class ActionValueTest(unittest.TestCase):
    def test_fitted_reranker_can_choose_a_legal_save(self):
        b,_=candidate()
        g=quote()
        a=next(x for x in g.legal_actions() if x.kind=="city")
        with patch.object(DefenseBot,"choose",return_value=a),patch.object(b,"score",return_value=1.):
            picked=b.choose(g.view())
        self.assertEqual(picked,Action("end"))
        g.step(picked)
        self.assertEqual(g.active,1)

    def test_direct_city_win_not_replaced_by_any_weighted_alternative(self):
        g=Game(81);g.phase="main";nine(g,0)
        g.transfer(None,0,bundle([2,3,3,4,4,4]))
        b,_=candidate(weight=10.)
        w=b.choose(g.view());self.assertEqual(w.kind,"city")
        g.step(w);self.assertEqual(g.winner,0)

    def test_inherited_terminal_road_is_not_reranked(self):
        g=quote();g.transfer(None,0,bundle([0,1]))
        from board import INCIDENT
        a=Action("road",(INCIDENT[0][0],))
        self.assertIn(a,g.legal_actions())
        b,_=candidate()
        with patch.object(b,"score",side_effect=lambda _,x:1000 if x==a else 0):
            self.assertFalse(proposals(b,g.view(),a))

    def test_player_trade_and_pre_roll_behaviors_not_intercepted(self):
        b,_=candidate()
        g=quote()
        g.transfer(None,1,bundle([0]))
        a=Action("offer",(1,bundle([4]),bundle([0])))
        with patch.object(DefenseBot,"choose",return_value=a),patch.object(b,"score",return_value=1.):
            self.assertEqual(b.choose(g.view()),a)
        v=replace(g.view(),phase="roll",actions=(Action("roll"),))
        self.assertEqual(b.choose(v),Action("roll"))

    def test_feature_dimensions_and_small_browser_checkpoint(self):
        b,c=candidate()
        g=quote();v=g.view()
        data=features(b,v,Action("buy"),b.score(v,Action("buy")),context(v))
        self.assertEqual(len(data),len(FEATURES))
        self.assertLess(len(json.dumps(c).encode()),8192)
        with self.assertRaises(ValueError):
            read_value({"weights":[float("inf")]*len(FEATURES),"floor":.2})

if __name__=="__main__":unittest.main()
