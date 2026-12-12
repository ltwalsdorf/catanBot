import unittest
from dataclasses import replace
from unittest.mock import patch

from planning_early_plan import FEATURES,HORIZON,PLANS,DefenseBot,apply_plan,context,policy,read_plan
from simulator import Action,Game,bundle
from diagnose_dice_variance import dice
from test_planning_trade_defense import RELEASE,nine


def candidate(plan="develop"):
    weights={p:[0.]*len(FEATURES) for p in PLANS}
    weights[plan][0]=1.
    return policy(91,0,RELEASE|{"architecture":"planning-early-plan-v1",
                               "early_plan":{"weights":weights,"floor":.02,"turns":HORIZON}})


def post_setup(seed=31):
    game=Game(seed)
    for _ in range(16):game.step(game.legal_actions()[0])
    game.phase="main"
    return game


class EarlyPlanTests(unittest.TestCase):
    def test_context_matches_checkpoint_and_win_gate(self):
        v=post_setup().view()
        self.assertEqual(len(context(v)),len(FEATURES))
        b=candidate()
        post_setup().validate(b.choose(v))
        self.assertEqual(b.early_start,0)
        self.assertEqual(b.early_plan,"develop")

    def test_preserves_trade_choice_and_development_actions(self):
        g=post_setup();v=g.view();b=candidate()
        for a in (Action("offer",(1,bundle([1]),bundle([0]))),Action("knight"),Action("accept"),Action("monopoly",(3,))):
            self.assertIs(apply_plan(b,v,a,"develop",v.turn),a)

    def test_selects_legal_buy_and_ends_after_four_own_turns(self):
        g=post_setup()
        g.transfer(None,0,bundle([2,3,4]))
        g.deck=g.deck or ["knight"]
        v=g.view();b=candidate();end=Action("end")
        self.assertIn(Action("buy"),v.actions)
        def score(_view,a,_length=None):return 0. if a.kind=="end" else -.25 if a.kind=="buy" else -8.
        with patch.object(b,"score",side_effect=score):
            self.assertEqual(apply_plan(b,v,end,"develop",0),Action("buy"))
            self.assertEqual(apply_plan(b,replace(v,turn=16),end,"develop",0),end)

    def test_does_not_tweak_direct_wins_or_opponent_turn(self):
        g=Game(17);g.phase="main";nine(g,0)
        g.transfer(None,0,bundle([3,3,4,4,4]))
        b=candidate()
        v=g.view();a=next(a for a in v.actions if a.kind=="city")
        self.assertEqual(apply_plan(b,v,a,"develop",0),a)
        v=replace(v,turn=1)
        self.assertEqual(apply_plan(b,v,Action("end"),"develop",0),Action("end"))

    def test_never_locks_a_plan_during_setup_or_roll(self):
        g=Game(78);b=candidate()
        self.assertEqual(b.choose(g.view()).kind,"settlement")
        self.assertIsNone(b.early_start)
        g=post_setup();g.phase="roll"
        self.assertEqual(b.choose(g.view()).kind,"roll")
        self.assertIsNone(b.early_start)

    def test_real_off_turn_trade_before_first_main_does_not_lock_plan(self):
        g=post_setup()
        g.turn=1;g.active=1
        g.transfer(None,1,bundle([0]))
        g.transfer(None,0,bundle([1]))
        g.step(Action("offer",(0,bundle([0]),bundle([1]))))
        b=candidate()
        self.assertEqual(g.actor,0)
        g.validate(b.choose(g.view()))
        self.assertIsNone(b.early_start)
        self.assertIsNone(b.early_plan)

    def test_same_public_anchor_is_independent_of_future_dice(self):
        a,b=post_setup(191),post_setup(191)
        a.dice=dice(8545317)
        b.dice=dice(8545318)
        p,q=candidate(),candidate()
        self.assertEqual(p.choose(a.view()),q.choose(b.view()))
        self.assertEqual((p.early_plan,p.early_start),(q.early_plan,q.early_start))

    def test_invalid_turn_count(self):
        payload={"weights":{p:[0.]*len(FEATURES) for p in PLANS},"floor":.05,"turns":True}
        with self.assertRaises(ValueError):read_plan(payload)


if __name__=="__main__":unittest.main()
