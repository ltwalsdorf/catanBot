import unittest
from copy import deepcopy
from unittest.mock import patch
from planning_offer_response import FEATURES as R
from planning_offer_value import DefenseBot,FEATURES,features,options,policy,read_value
from simulator import Action,Game,bundle
from run import Bot,Simulation
from diagnose_dice_variance import dice
from test_planning_offer_response import fixture
from test_planning_trade_defense import RELEASE,nine


def candidate():
    b=policy(33,0,RELEASE|{"architecture":"planning-offer-value-v1",
                          "trade_defense":{"loss":14.,"own_build":0.,"opponent":0.,"immediate_threat":0.,"reserve":0.},
                          "offer_value":{"weights":[1.]+[0.]*(len(FEATURES)-1),"response_prior":[0.]*len(R),"floor":.04}})
    b.beliefs=lambda p:{(0,0,0,0,3):.65,(0,0,2,0,1):.35}
    return b


class OfferValueTests(unittest.TestCase):
    def test_offer_features_distinguish_affordability_and_value(self):
        game,a=fixture();b=candidate();v=game.view()
        price=Action("offer",(1,bundle([0]),bundle([4,4,4])))
        x=features(b,v,a,b.response_prior,());y=features(b,v,price,b.response_prior,())
        self.assertEqual(len(x),len(FEATURES))
        self.assertAlmostEqual(x[1],1.)
        self.assertAlmostEqual(y[1],.65)
        self.assertAlmostEqual(y[2],.325)
        self.assertGreater(y[4],x[4])

    def test_alternatives_are_legal_and_actual_offers_keep_allowance_used(self):
        game,a=fixture();b=candidate();v=game.view()
        with patch.object(DefenseBot,"offers",return_value=iter(((1.,a),))):
            for alternative,d,_ in options(b,v,a,b.response_prior):
                self.assertEqual(len(d),len(FEATURES))
                game.validate(alternative)
        result=Action("offer",(1,bundle([0]),bundle([4,4])))
        def choose(obj,view):
            obj.last_offer=view.turn
            return a
        with patch.object(DefenseBot,"choose",autospec=True,side_effect=choose):
            with patch("planning_offer_value.options",return_value=[(result,[1.]+[0.]*(len(FEATURES)-1),0.)]):
                self.assertEqual(b.choose(v),result)
                self.assertEqual(b.last_offer,v.turn)
        with patch.object(DefenseBot,"choose",autospec=True,side_effect=choose):
            with patch("planning_offer_value.options",return_value=[(Action("end"),[1.]+[0.]*(len(FEATURES)-1),0.)]):
                b.last_offer=-1
                self.assertEqual(b.choose(v),Action("end"))
                self.assertEqual(b.last_offer,-1)

    def test_nine_points_quote_is_not_changed(self):
        game=Game(88);game.phase="main";nine(game,0);b=candidate();v=game.view();a=Action("offer",(1,bundle([0]),bundle([4])))
        self.assertEqual(options(b,v,a,b.response_prior),[])

    def test_preserves_real_game_winning_purchase_of_premium(self):
        game=Game(411);game.phase="main";nine(game,0);b=candidate()
        game.transfer(None,0,bundle([0,0,3,3,4,4]))
        game.transfer(None,1,bundle([2,4]))
        game.step(Action("offer",(1,bundle([0]),bundle([2]))))
        game.step(Action("counter",(0,bundle([4]),bundle([0,0]))))
        self.assertEqual(b.choose(game.view()),Action("accept"))
        game.step(Action("accept"))
        self.assertEqual(b.choose(game.view()),Action("confirm"))
        game.step(Action("confirm"))
        game.step(next(x for x in game.legal_actions() if x.kind=="city"))
        self.assertEqual(game.winner,0)

    def test_identical_forced_offer_matches_natural_continuation(self):
        # Real proposals, views and legal engine responses; no mock of the offer allowance.
        seed=8425150
        cfg=RELEASE|{"trade_defense":{"loss":14.,"own_build":0.,"opponent":0.,"immediate_threat":0.,"reserve":0.}}
        focal=policy(seed*4,0,cfg)
        sims=Simulation(seed,[focal]+[Bot(seed*4+i) for i in (1,2,3)],resource_observers=True)
        natural=forced=None
        while sims.game.winner is None and len(sims.actions)<2000:
            bot,v=sims.decision()
            a=bot.choose(v)
            if v.seat==0 and a.kind=="offer":
                natural=deepcopy(sims)
                forced=deepcopy(sims)
                natural.game.dice=dice(seed+v.turn)
                forced.game.dice=dice(seed+v.turn)
                # Equal values but use a newly built action in the counterfactual branch.
                forced.advance(Action("offer",tuple(a.args)))
                natural.advance(a)
                quote_turn=v.turn
                self.assertEqual(forced.bots[0].last_offer,quote_turn)
                break
            sims.advance(a)
        self.assertIsNotNone(natural)
        for s in (natural,forced):
            for _ in range(20000):
                if s.game.winner is not None:
                    break
                b,v=s.decision()
                a=b.choose(v)
                if v.seat==0 and a.kind=="offer":
                    self.assertGreater(v.turn,quote_turn)
                s.advance(a)
            self.assertIsNotNone(s.game.winner)
        self.assertEqual(natural.actions,forced.actions)
        self.assertEqual(natural.game.winner,forced.game.winner)

    def test_reject_invalid_settings(self):
        with self.assertRaises(ValueError):
            read_value({"weights":[0.]*len(FEATURES),"response_prior":[0.]*len(R),"floor":True})


if __name__=="__main__":unittest.main()
