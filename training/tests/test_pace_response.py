from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
from planning_pace_response import PaceBot,FIELDS,pressure,vector,read
from planning_winning_offer import WinningOfferBot
from simulator import Action

class PaceResponseTests(TestCase):
    def test_hidden_vp_does_not_enter_pace_features(self):
        v=NS(board=1,buildings=(),roads=(),robber=0,seat=1,scores=(4,6,7,2),
             development=(("point",4),("knight",5)),turn=21,hand_sizes=(1,2,3,4),
             development_sizes=(0,2,3,4),knights_played=(1,0,3,1),army_award=2,road_award=None)
        with patch("planning_pace_response.infrastructure",return_value=((.3,.2,0.,.4,1.,0.,.5,4),)*4):
            x=vector(v)
        self.assertEqual(len(x[1]),len(FIELDS))
        self.assertEqual(x[1][1],5/9)
        self.assertEqual(x[2][1],7/9)

    def test_scores_enter_relative_not_as_generic_multiplier(self):
        v=NS(seat=0)
        same=((1.,5/9)+(0.,)*(len(FIELDS)-2),)*4
        self.assertEqual(pressure(v,same,[0.]*len(FIELDS)),0.)
        advanced=list(same);advanced[1]=(1.,8/9)+(0.,)*(len(FIELDS)-2)
        self.assertAlmostEqual(pressure(v,advanced,[0.]*len(FIELDS)),.75)

    def test_certificate_stays_authoritative(self):
        a=Action("buy");b=PaceBot.__new__(PaceBot);b.cert_queue=(a,);b.cert_turn=7;b.pace=((0.,)*len(FIELDS),5.,"tempo")
        with patch.object(WinningOfferBot,"choose",return_value=a),patch("planning_pace_response.vector") as f:
            self.assertEqual(a,b.choose(NS(turn=7,actions=(a,))))
            f.assert_not_called()

    def test_invalid_model(self):
        with self.assertRaises(ValueError):read({"weights":[0.]*len(FIELDS),"scale":3,"profile":"none"})
