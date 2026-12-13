import unittest
from unittest.mock import patch
from board import INCIDENT,NEIGHBORS
from planning_settlement_race import FEATURES,accessible_rivals,claim_probability,policy,proposals,read_race
from planning_trade_defense import DefenseBot
from simulator import Action,Game,bundle
from test_planning_trade_defense import RELEASE


def candidate():
    w=[0.]*len(FEATURES);w[FEATURES.index("direct_rival_race")]=.9
    cfg=RELEASE|{"architecture":"planning-settlement-race-v1",
                 "trade_defense":{"loss":14.,"own_build":0.,"opponent":0.,"immediate_threat":0.,"reserve":0.},
                 "settlement_race":{"weights":w,"floor":.05}}
    b=policy(17,0,cfg)
    b.beliefs=lambda p:{(1,1,1,1,0):.75,(0,1,1,1,1):.25}
    return b


def position(adjacent=False):
    g=Game(101);g.phase="main"
    v=next(i for i,e in enumerate(INCIDENT) if len(e)==3)
    g.roads[INCIDENT[v][0]]=0
    if not adjacent:
        g.roads[INCIDENT[v][1]]=1
    else:
        t=next(q for q in NEIGHBORS[v] if len(INCIDENT[q])>1)
        g.roads[next(e for e in INCIDENT[t] if e not in INCIDENT[v])]=1
    g.transfer(None,0,bundle([0,1,2,3]))
    g.transfer(None,1,bundle([0,1,2,3]))
    return g,v


class SettlementRaceTest(unittest.TestCase):
    def test_rival_starts_on_same_site_and_our_settlement_takes_it(self):
        g,v=position()
        b=candidate()
        self.assertIn(Action("settlement",(v,)),g.legal_actions())
        self.assertIn(v,accessible_rivals(g.view(),v)[1])
        with patch.object(DefenseBot,"choose",return_value=Action("end")),patch.object(b,"score",return_value=0.):
            a=b.choose(g.view())
        self.assertEqual(a,Action("settlement",(v,)))
        g.step(a)
        self.assertEqual(g.buildings[v],(0,1))
        self.assertFalse(accessible_rivals(g.view(),v))

    def test_neighbor_rival_is_counted_as_a_distinct_distance_rule_contest(self):
        g,v=position(True)
        rival_sites=accessible_rivals(g.view(),v)[1]
        self.assertNotIn(v,rival_sites)
        self.assertTrue(set(rival_sites).intersection(NEIGHBORS[v]))

    def test_rival_piece_cap_removes_threat(self):
        g,v=position()
        for i in range(5):
            site=next(j for j,p in enumerate(g.buildings)
                      if j!=v and j not in NEIGHBORS[v] and p is None
                      and not any(g.buildings[n] for n in NEIGHBORS[j]))
            g.buildings[site]=(1,1)
        self.assertNotIn(1,accessible_rivals(g.view(),v))

    def test_public_belief_readiness_is_marginal_and_turn_distance_is_visible(self):
        g,v=position()
        b=candidate()
        self.assertAlmostEqual(claim_probability(b,g.view(),1),.75+.28*.25)
        g.transfer(None,2,bundle([0,1,2,3]))
        self.assertAlmostEqual(claim_probability(b,g.view(),2),.70*(.75+.28*.25))

    def test_never_changes_other_phases_or_preempts_existing_victory(self):
        from dataclasses import replace
        g,v=position();b=candidate();obs=g.view()
        self.assertFalse(proposals(b,replace(obs,phase="roll"),Action("end")))
        self.assertFalse(proposals(b,replace(obs,scores=(9,0,0,0)),Action("end")))
        self.assertFalse(proposals(b,obs,Action("offer",(1,bundle([0]),bundle([4])))))

    def test_rejects_invalid_checkpoint(self):
        with self.assertRaises(ValueError):read_race({"weights":[],"floor":.1})

if __name__=="__main__":unittest.main()
