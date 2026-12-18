from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from simulator import Action, COSTS
import census_point_trade_recipient as c


class TestPointTradeRecipient(TestCase):
    def setUp(self):
        hand = list(COSTS["city"])
        self.need = next(i for i,n in enumerate(hand) if n)
        self.spare = next(i for i,n in enumerate(hand) if not n)
        hand[self.need] -= 1
        hand[self.spare] += 1
        self.give = tuple(int(i==self.spare) for i in range(5))
        self.take = tuple(int(i==self.need) for i in range(5))
        self.v = SimpleNamespace(phase="main", offer=None, seat=0, turn=12, hand=tuple(hand),
                                 roads=(), buildings=((0,1),), scores=(3,5,4,4), hand_sizes=(5,4,3,2))

    @patch.object(c, "access", return_value=[])
    @patch.object(c, "certificate", return_value=None)
    def test_same_price_and_public_recipient(self,*_):
        q = c.menu(self.v,Action("offer",(1,self.give,self.take)))
        self.assertEqual(q["goals"],["city"])
        self.assertEqual((q["anchor"],q["alternate"],q["direction"]),(1,2,"lower"))
        self.assertEqual((q["give"],q["take"]),(self.give,self.take))

    @patch.object(c, "access", return_value=[])
    @patch.object(c, "certificate", return_value=None)
    def test_size_score_and_broadcast_guards(self,*_):
        a = Action("offer",(1,self.give,self.take))
        self.assertIsNone(c.menu(self.v,Action("offer",(None,self.give,self.take))))
        self.v.hand_sizes = (5,4,0,0)
        self.assertIsNone(c.menu(self.v,a))
        self.v.hand_sizes = (5,4,3,2)
        self.v.scores = (3,5,5,5)
        self.assertIsNone(c.menu(self.v,a))
        self.v.scores = (3,5,4,8)
        self.assertIsNone(c.menu(self.v,a))

    @patch.object(c, "access", return_value=[])
    @patch.object(c, "certificate", return_value=True)
    def test_wins_and_existing_funding_stay_untouched(self,*_):
        a = Action("offer",(1,self.give,self.take))
        self.assertIsNone(c.menu(self.v,a))
        self.v.hand = tuple(n+m for n,m in zip(COSTS["city"],self.give))
        self.assertEqual(c.funded(self.v,self.give,self.take),[])
