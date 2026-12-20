from collections import Counter
import unittest
import train_stratified_deck_buy_rank as lab


class DeckStratificationTest(unittest.TestCase):
    def test_conditional_shuffle(self):
        cards=["roads","point","knight","knight"]
        draws=[lab.conditional_deck(cards,"knight",t) for t in range(36)]
        self.assertTrue(all(d[-1]=="knight" and Counter(d)==Counter(cards) for d in draws))
        self.assertEqual(len({tuple(d[:-1]) for d in draws}),6)
        self.assertEqual(cards,["roads","point","knight","knight"])

    def test_strata_weight_by_multiplicity(self):
        row=dict(strata=[["rare",1,[3,"rare",[0,20],[1,20]]],
                         ["common",4,[4,"common",[1,22],[0,22]]]])
        self.assertAlmostEqual(lab.target(row,"strata"),-.6)
