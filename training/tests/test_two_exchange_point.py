from types import SimpleNamespace
from unittest import TestCase
from board import EDGES, NEIGHBORS
from simulator import Action
from train_two_exchange_point import gap, plans, schedule


class TestTwoExchangePoint(TestCase):
    def fixture(self, hand, bank=(11,19,19,17,18)):
        return SimpleNamespace(seat=0,buildings=((0,1),)+(None,)*(len(NEIGHBORS)-1),
                               roads=(None,)*len(EDGES),hand=hand,bank=bank,scores=(3,3,3,3),
                               road_award=None,board=SimpleNamespace(ports=()),
                               actions=(Action("bank",(0,4)),))

    def test_two_fully_payable_swaps_to_one_city(self):
        view=self.fixture((8,0,0,2,1))
        p=list(plans(view))
        self.assertEqual(len(p),1)
        first,second,city,state=p[0]
        self.assertEqual(first,Action("bank",(0,4)))
        self.assertEqual(second,first)
        self.assertEqual(city,Action("city",(0,)))
        self.assertEqual(state.hand,(0,0,0,2,3))
        self.assertEqual(gap(state.hand,"city"),0)

    def test_no_second_trade_without_ore_or_payment(self):
        self.assertEqual(list(plans(self.fixture((8,0,0,2,1),(11,19,19,17,1)))),[])
        self.assertEqual(list(plans(self.fixture((7,0,0,2,1)))),[])

    def test_not_a_two_exchange_plan_if_one_suffices(self):
        self.assertEqual(list(plans(self.fixture((8,0,0,2,2)))),[])

    def test_distinct_board_floor_not_menu_count(self):
        rows=[dict(seed=10,seat=i%4,strict=bool(i%2),order=0,position={}) for i in range(30)]
        self.assertEqual(schedule(rows,"fit"),[])
