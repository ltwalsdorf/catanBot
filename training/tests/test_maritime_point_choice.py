import unittest
from types import SimpleNamespace

from simulator import Action
from train_maritime_point_choice import plan,fit,metrics


class MaritimePointChoiceTest(unittest.TestCase):
    def test_never_trade_when_build_already_funded(self):
        target=Action("city",(3,))
        exchange=Action("bank",(0,4))
        bot=SimpleNamespace(score=lambda _,a:0)
        funded=SimpleNamespace(hand=(0,0,0,2,3))
        improved=SimpleNamespace(hand=(3,1,1,2,3))
        result=plan(bot,None,"city",[target],funded,[(None,funded),(exchange,improved)])
        self.assertEqual(result["actions"],[["city",[3]]])
        self.assertEqual(result["residue"],[0]*5)

    def test_terminal_labels_distinguish_paired_complete_builds(self):
        rows=[dict(strict=False,position=dict(x=[1]+[0]*11),
                   outcomes=[[[0,0,30],[0,1,31],[1,2,25]]]*8)]
        m=fit(rows)
        d=metrics(rows,m)["0"]
        self.assertEqual((d["contest"],d["city"],d["settlement"]),(8,0,8))
        self.assertEqual((d["contest_settlement"],d["anchor_settlement"]),(8,0))
