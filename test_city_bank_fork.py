from unittest import TestCase

from board import EDGES
from simulator import Action,Game
from train_city_bank_fork import SEED, bank_hand, describe, fit, only_missing, option


class CityBankForkTest(TestCase):
    def state(self,hand):
        g=Game(303)
        g.phase="main"
        g.buildings[EDGES[0][0]]=(0,1)
        g.transfer(None,0,hand)
        return g

    def test_exact_exchange_closes_one_card_city_deficit(self):
        g=self.state((4,0,0,2,2))
        a=Action("bank",(0,1))
        v=g.view()
        b,base,alt,ds=option(g,v,a,lambda _:0)
        self.assertEqual((b,base,alt,ds),(Action("bank",(0,4)),1,0,0))
        self.assertEqual(sum(bank_hand(g,v,a)),sum(bank_hand(g,v,b)))
        g.step(b)
        self.assertTrue(any(x.kind=="city" for x in g.legal_actions()))

    def test_costing_wheat_cannot_be_ignored_even_if_ore_missing(self):
        g=self.state((0,0,0,4,2))
        v=g.view()
        a=Action("bank",(3,1))
        self.assertIsNone(option(g,v,a,lambda _:0))

    def test_enumerates_only_available_bank_inventory(self):
        g=self.state((4,0,0,2,2))
        g.transfer(None,1,(0,0,0,0,17))
        self.assertEqual(only_missing(g.players[0].cards,"city"),4)
        self.assertIsNone(option(g,g.view(),Action("bank",(0,1)),lambda _:0))

    def test_censored_pairs_are_not_losses(self):
        base=dict(won=1,near={"city":0,"settlement":0,"road":0,"vp":3})
        alt=dict(won=1,near={"city":1,"settlement":0,"road":0,"vp":4})
        ctx=dict(alt_deficit=0,settlement_deficit_change=0,tapes=[
            [8,base,alt],[9,base,dict(censored="graph_padded_index_19")]])
        x=describe([dict(seed=1,case=ctx)],"no_settlement_loss_close")
        self.assertEqual(x["net"]["censored_pairs"],1)
        self.assertEqual(x["board_mean_city_structure_win"],(1,1,0))

    def test_fit_can_select_only_if_both_markets_have_support(self):
        base=dict(won=1,near={"city":0,"settlement":0,"road":0,"vp":3})
        alt=dict(won=1,near={"city":1,"settlement":0,"road":0,"vp":4})
        ctx=dict(alt_deficit=0,settlement_deficit_change=0,tapes=[[8,base,alt]])
        rows=[dict(seed=i,case=ctx) for i in range(SEED,SEED+9)]
        self.assertIsNone(fit({"mixed":rows,"strict":rows[:7]})[1])
        self.assertIsNotNone(fit({"mixed":rows,"strict":rows})[1])
