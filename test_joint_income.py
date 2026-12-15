import unittest
from types import SimpleNamespace
from unittest.mock import patch
from simulator import Action, Game
from planning_joint_income import JointIncomeBot, WinningOfferBot, options, funding
import train_joint_income as tr


class JointIncomeTests(unittest.TestCase):
    def test_same_marginals_different_joint_probability(self):
        positive=[((0,0,0,0,0),18),((1,1,0,0,0),18)]
        exclusive=[((1,0,0,0,0),18),((0,1,0,0,0),18)]
        needs=((0,1),(1,1))
        self.assertEqual(funding(positive,needs),(.5,.25))
        self.assertEqual(funding(exclusive,needs),(0.,.25))

    def test_observed_legal_menu_matches_pilot_and_preserves_lock(self):
        # Positive regression case from the frozen pilot, not extra efficacy evidence.
        g=Game(21647007)
        g.turn=48;g.active=0;g.phase="main";g.robber=17
        for i,p,n in ((13,0,1),(16,1,1),(25,2,2),(27,3,1),(34,1,2),(37,3,1),
                      (39,0,1),(44,3,1),(46,0,1),(50,2,1)):
            g.buildings[i]=(p,n)
        for p, edges in enumerate(((13,19,20,26,27,35,56,58,59,65),(3,5,12,14,22,41),
                                   (30,36,37,38,43,64,69),(39,47,53,54,55,61,62,67,68))):
            for i in edges:
                g.roads[i]=p
        g.players[0].cards[:]=(1,3,1,4,2)
        v=g.view()
        a,b=Action("settlement",(8,)),Action("settlement",(18,))
        g.validate(a);g.validate(b)
        bot=JointIncomeBot.__new__(JointIncomeBot)
        bot.joint_income=("joint",15.)
        bot.last_certificate=bot.last_winning_quote=()
        bot.score=lambda _,x: 3. if x==a else 2.4 if x==b else -2.
        for lock in (False,True):
            bot.cert_queue=(a,) if lock else ()
            with patch.object(WinningOfferBot,"choose",return_value=a):
                self.assertEqual(bot.choose(v),a if lock else b)
            end=SimpleNamespace(winner=None)
            def advance(action):
                self.assertEqual(action,a)
                end.winner=0
            fake=SimpleNamespace(game=end,decision=lambda:(bot,v),advance=advance)
            with patch.object(bot,"choose",return_value=a),patch.object(tr,"Simulation",return_value=fake),                  patch.object(tr.core,"seats_for",return_value=()):
                row=tr.pilot({},(21647007,1,0))
            self.assertEqual(row[3]["15.0"],{"untouched" if lock else "joint_only":1})
        with self.assertRaises(ValueError):
            options(bot,v,a,locked="joint",mode="marginal")
