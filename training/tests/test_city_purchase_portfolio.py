from types import SimpleNamespace
import unittest

from board import EDGES, POINTS, TILES
from simulator import COSTS
import train_city_purchase_portfolio as job


class CityPurchasePortfolioTest(unittest.TestCase):
    def scenario(self,bank=19):
        i,j=TILES[0][:2]
        n=[0]*len(TILES)
        n[0]=6
        buildings=[None]*len(POINTS)
        buildings[i]=(0,1)
        buildings[j]=(1,1)
        return i,j,SimpleNamespace(seat=0,robber=1,buildings=tuple(buildings),roads=(None,)*len(EDGES),
                   hand=COSTS["city"],bank=(bank,)*5,development_remaining=3,
                   board=SimpleNamespace(numbers=n,resources=[4]*len(TILES)))

    def test_tapes_are_probability_weighted(self):
        self.assertEqual(len(job.TUPLES),1001)
        self.assertAlmostEqual(float(job.TAPE_W.sum()),1.)

    def test_upgrade_receives_twice_and_contested_shortage_cancels(self):
        i,_,v=self.scenario()
        self.assertEqual(job.payouts(v,i)[4,4],2)
        v.bank=(2,)*5
        self.assertEqual(job.payouts(v,i)[4,4],0)
        b=list(v.buildings)
        b[TILES[0][1]]=None
        v.buildings=tuple(b)
        v.bank=(1,)*5
        self.assertEqual(job.payouts(v,i)[4,4],1)

    def test_unfunded_recipe_and_observed_robber(self):
        i,_,v=self.scenario()
        v.robber=0
        self.assertEqual(job.forecast(v,i),([0.]*4,[0.]*4,0.,0.))
