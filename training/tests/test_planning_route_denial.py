import unittest
from dataclasses import replace
from copy import deepcopy

from planning_certified_finish import State,initial
from planning_route_denial import FEATURES,estimate,funded,loss_value,near_candidate,options,policy,read_denial
from simulator import Action,Game,bundle
from test_planning_certified_finish import road_cut
from test_planning_trade_defense import RELEASE,nine

OVERLAY={"depth":4,"road_card":True,"late_cards":False,"budget":420}


def newbot(seat=0):
    return policy(9,seat,RELEASE|{"architecture":"planning-route-denial-v1",
                  "route_denial":{"weights":[0.]*len(FEATURES),"floor":.04,"overlay":OVERLAY}})


class RouteDenialTest(unittest.TestCase):
    def test_bank_then_city_is_a_funded_route_not_immediate_city(self):
        g=Game(8665200);g.phase="main";nine(g,0)
        g.board=replace(g.board,ports=()) # isolate the four-for-one bank route
        g.transfer(None,0,bundle([0,0,0,0,3,3,4,4]))
        v=g.view()
        self.assertFalse(any(a.kind=="city" for a in v.actions))
        n=initial(v)
        self.assertIs(funded(g.board,n,0,1),False)
        self.assertIs(funded(g.board,n,0,3),True)
        self.assertEqual(loss_value(g.board,n,0,3),(True,1.))
        g.step(Action("bank",(0,4)));g.step(next(a for a in g.legal_actions() if a.kind=="city"))
        self.assertEqual(g.winner,0)

    def test_seven_point_road_cut_exception_checks_visible_geometry(self):
        g=road_cut()
        v=g.view(seat=1)
        self.assertTrue(near_candidate(v,0))
        self.assertTrue(funded(g.board,initial(g.view()),0,2))
        no_roads=replace(v,roads=(None,)*len(v.roads))
        self.assertFalse(near_candidate(no_roads,0))

    def test_irrelevant_card_theft_does_not_block_current_city(self):
        g=Game(8665300);g.phase="main";nine(g,0)
        g.transfer(None,0,bundle([0,1,2,3,3,4,4,4]))
        v=g.view()
        n=initial(v)
        granted=loss_value(g.board,n,0,1)
        self.assertEqual(granted,(True,5/8))
        self.assertTrue(funded(g.board,replace(n,hand=bundle([0,1,3,3,4,4,4])),0,1))

    def test_only_visible_vp_and_supplied_public_posterior(self):
        g=Game(8665400);g.phase="main";nine(g,1)
        g.transfer(None,1,bundle([3,3,4,4,4]))
        a,b=deepcopy(g),deepcopy(g)
        b.players[1].development.append(("point",0))
        b.deck.remove("point")
        x=newbot(0);x.beliefs=lambda r:{bundle([3,3,4,4,4]):1.}
        self.assertEqual(estimate(x,a.view(seat=0),1),estimate(x,b.view(seat=0),1))
        self.assertEqual(estimate(x,a.view(seat=0),1),(1.,1.))

    def test_no_rerank_outside_robber_or_without_imminent_rival(self):
        g=Game(886);g.phase="main";n=newbot()
        self.assertEqual(options(n,g.view(),Action("end")),[])

    def test_validate_config(self):
        with self.assertRaises(ValueError):read_denial({"weights":[0.]*len(FEATURES),"floor":True,"overlay":OVERLAY})


if __name__=="__main__":unittest.main()
