from unittest import TestCase

from audit_loss_paths import Trace, end_state, outcome, sites, summary
from board import EDGES
from run import Simulation
from simulator import Action, Game


class LossPathsTest(TestCase):
    def state(self, hand, settlement=True):
        g = Game(82)
        g.phase = "main"
        if settlement:
            g.buildings[EDGES[0][0]] = (0, 1)
        g.transfer(None, 0, hand)
        return g

    def test_routes_count_legal_sites_first(self):
        g = self.state((4,4,4,4,4),False)
        self.assertEqual(sites(g,0),(0,0))
        self.assertEqual(end_state(g,g.view()),"no_sites")

    def test_exact_bank_payment_for_city(self):
        # Trade wood, not the wheat required for the resulting city.
        g = self.state((4,0,0,2,2))
        self.assertEqual(end_state(g,g.view()),"one_bank")
        g.step(Action("bank",(0,4)))
        self.assertEqual(end_state(g,g.view()),"funded")

    def test_payment_destroys_funding_and_stock_can_block_bank(self):
        g = self.state((0,0,0,4,2))
        self.assertEqual(end_state(g,g.view()),"one_card")
        g = self.state((4,0,0,2,2))
        g.transfer(None,1,(0,0,0,0,17))
        self.assertEqual(end_state(g,g.view()),"one_card")

    def test_end_snapshots_exclude_early_and_track_opportunities_without_builds(self):
        g = self.state((4,0,0,2,2))
        tr = Trace()
        tr.read_end(g,g.view(),False)
        self.assertEqual(tr.snapshots,{})
        g.turn = 20
        tr.read_end(g,g.view(),True)
        self.assertEqual(tr.snapshots["6"],(1,0,1,1,0,1))
        self.assertEqual(tr.ends,{"one_bank":2,"no_build:one_bank":1})
        self.assertEqual(tr.ends8,{})

    def test_trade_resource_balance_credits_beneficiary_not_confirmer(self):
        s = Simulation(82,[None]*4)
        g = s.game
        g.phase = "main"
        g.transfer(None,0,(3,0,0,0,0))
        g.transfer(None,1,(0,1,0,0,0))
        s.advance(Action("offer",(1,(3,0,0,0,0),(0,1,0,0,0))))
        s.advance(Action("accept"))
        start = len(g.events)
        s.advance(Action("confirm"))
        tr0, tr1 = Trace(), Trace()
        for e in g.events[start:]:
            tr0.count(g,0,e,"main")
            tr1.count(g,1,e,"main")
        self.assertEqual((tr0.flow["trade"],tr1.flow["trade"]),(-2,2))
        self.assertEqual((tr0.trade_net["premium"],tr1.trade_net["premium"]),(0,1))

    def test_censored_is_never_scored_as_a_loss(self):
        r = dict(seed=82,seat=0,order=0,censored="graph_padded_index_19")
        self.assertEqual(outcome(r),"censored")
        self.assertEqual(summary([r]),{"censored":{"games":1,"boards":1}})
