import unittest
from unittest.mock import patch
from league_mix import order_of,league_seats

class LeagueMixtureTests(unittest.TestCase):
    def test_trade_swap_keeps_all_other_seat_order(self):
        p=[order_of("premium",i) for i in range(6)]
        d=[order_of("defense",i) for i in range(6)]
        self.assertEqual(len(set(p)),6)
        self.assertEqual([tuple("defense" if k=="premium" else k for k in row) for row in p],d)
        self.assertEqual([r.index("incumbent") for r in p].count(0),2)

    def test_exact_champion_candidate_and_swap_get_proper_rotated_seats(self):
        with patch("league_mix._INCUMBENT","exact-70"),patch("league_mix._LEAGUE",{"premium":"exact-31"}),patch("league_mix.policy",side_effect=lambda s,f,c:(s,f,c)),patch("league_mix.standard.bot",side_effect=lambda k,s,f:(s*4+f,f,k)):
            lst=league_seats("candidate",100,2,("incumbent","graph","premium"))
        self.assertEqual(lst,[(400,0,"exact-70"),(401,1,"graph"),(402,2,"candidate"),(403,3,"exact-31")])
