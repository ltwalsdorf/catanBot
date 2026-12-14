from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from planning_robber_duration import DurationBot,FIELDS,probability,read,rolls
from planning_winning_offer import WinningOfferBot
from simulator import Action

def observation(development_sizes):
    return SimpleNamespace(seat=0,development_sizes=development_sizes,
                           knights_played=(0,0,2,0),army_award=None,scores=(5,8,6,4))

class RobberDurationTests(TestCase):
    def test_empty_hand_has_zero_knight_hazard(self):
        v=observation((1,0,2,0))
        self.assertEqual(0.,probability(v,1,(0.,2.,0.,0.),(0.,)*len(FIELDS)))

    def test_seven_survival_and_imminent_reply(self):
        w=(0.,)*len(FIELDS)
        nom=sum((5/6)**i for i in range(1,7))
        self.assertAlmostEqual(rolls(observation((0,0,0,0)),(0,0,0,0),w,True),nom)
        v=observation((1,1,0,0))
        self.assertAlmostEqual(rolls(v,(0,0,0,0),w,True,1),5/6)
        self.assertAlmostEqual(rolls(v,(0,0,0,0),w,False,1),5/12)
        # At the first candidate's next roll, the prospective victim with a
        # Knight and production exposed makes this placement less durable.
        w=(0.,0.,0.,0.,0.,1.,0.,0.)
        self.assertLess(rolls(v,(0,2,0,0),w,False),rolls(v,(0,0,2,0),w,False))

    def test_development_empty_scope_and_preserved_certificate(self):
        bot=DurationBot.__new__(DurationBot)
        a=Action("robber",(3,2))
        bot.cert_queue=(a,);bot.cert_turn=9
        bot.duration=((0.,)*len(FIELDS),5.)
        with patch.object(WinningOfferBot,"choose",return_value=a):
            self.assertEqual(a,bot.choose(SimpleNamespace(turn=9,actions=(a,))))
        self.assertIsNone(bot.duration_info)

    def test_invalid_checkpoint(self):
        for d in ({"weights":[float("nan")]*len(FIELDS),"scale":2.},
                  {"weights":[0.],"scale":1.},{"weights":[0.]*len(FIELDS),"scale":-1}):
            with self.assertRaises(ValueError):read(d)
