import unittest
from unittest.mock import patch
from planning_offer_response import FEATURES,candidates,policy,quote_data,read_response
from planning_trade_defense import DefenseBot
from simulator import Action,Game,bundle
from test_planning_trade_defense import RELEASE,nine


def candidate(strength=.45):
    w=[0.]*len(FEATURES);w[0]=1.;w[1]=-2.
    cfg=RELEASE|{"architecture":"planning-offer-response-v1",
                 "trade_defense":{"loss":14.,"own_build":0.,"opponent":0.,"immediate_threat":0.,"reserve":0.},
                 "offer_response":{"weights":w,"strength":strength,"alternatives":True}}
    b=policy(17,0,cfg)
    b.beliefs=lambda p:{(0,0,0,0,3):.65,(0,0,2,0,1):.35}
    return b


def fixture():
    g=Game(88);g.phase="main";g.buildings[0]=(0,1)
    g.transfer(None,0,bundle([0,0,3,3,4,4]))
    g.transfer(None,1,bundle([4,4,4]))
    quote=Action("offer",(1,bundle([0]),bundle([4])))
    return g,quote


class OfferResponseTest(unittest.TestCase):
    def test_quote_affordability_and_price_are_separate(self):
        g,one=fixture(); b=candidate()
        three=Action("offer",(1,bundle([0]),bundle([4,4,4])))
        p1,x1=quote_data(b,g.view(),one)
        p3,x3=quote_data(b,g.view(),three)
        self.assertAlmostEqual(p1,1.)
        self.assertAlmostEqual(p3,.65)
        self.assertEqual(x1[FEATURES.index("premium")],0.)
        self.assertEqual(x3[FEATURES.index("premium")],1.)

    def test_generated_one_two_three_quotes_keep_payment_nonnegative_and_legal(self):
        g,one=fixture();b=candidate()
        opts=candidates(b,g.view(),[(1.,one)])
        self.assertEqual({sum(a.args[2]) for a in opts},{1,2,3})
        for a in opts:
            self.assertEqual(a.args[:2],one.args[:2])
            self.assertEqual(sum(a.args[1]),1)
            g.validate(a)

    def test_no_proactive_effect_on_actual_win_accept_confirm_path(self):
        g=Game(411);g.phase="main";nine(g,0)
        g.transfer(None,0,bundle([0,0,3,3,4,4]))
        g.transfer(None,1,bundle([2,4]))
        g.step(Action("offer",(1,bundle([0]),bundle([2]))))
        g.step(Action("counter",(0,bundle([4]),bundle([0,0]))))
        b=candidate()
        self.assertEqual(b.choose(g.view()),Action("accept"));g.step(Action("accept"))
        self.assertEqual(b.choose(g.view()),Action("confirm"));g.step(Action("confirm"))
        g.step(next(a for a in g.legal_actions() if a.kind=="city"))
        self.assertEqual(g.winner,0)

    def test_disabled_calibration_preserves_score_and_quote(self):
        g,a=fixture();b=candidate(0.)
        with patch.object(DefenseBot,"offers",return_value=iter(((1.5,a),))):
            self.assertEqual(list(b.offers(g.view())),[(1.5,a)])

    def test_invalid_checkpoint(self):
        with self.assertRaises(ValueError):
            read_response({"weights":[0.]*len(FEATURES),"strength":1.,"alternatives":1})

if __name__=="__main__":unittest.main()
