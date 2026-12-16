from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from planning_dense_value import DIM
from planning_lap_backup import FEATURES,LapBackupBot,configure,rating,vector
from planning_winning_offer import WinningOfferBot
from simulator import Action

class LapBackupTests(TestCase):
    def test_direction_features_have_distinct_roles(self):
        a=[0.]*DIM;b=[1.]*DIM
        forward=vector(None,a,b,"bank","road",-.8)
        backward=vector(None,b,a,"road","bank",-.8)
        self.assertEqual(len(forward),FEATURES)
        self.assertEqual(forward[4:4+DIM],(1.,)*DIM)
        self.assertEqual(backward[4:4+DIM],(-1.,)*DIM)
        self.assertNotEqual(forward[4+DIM:],backward[4+DIM:])

    def test_hold_threshold_and_malformed_parameters(self):
        with self.assertRaises(ValueError):configure(dict(weights=[0.]*FEATURES,floor=float("nan")))
        w,f=configure(dict(weights=[0.]*FEATURES,floor=.04))
        self.assertLess(rating(w,vector(None,[0.]*DIM,[0.]*DIM,"bank","road",-1.)),f)

    def test_certificate_moves_are_not_reranked(self):
        b=LapBackupBot.__new__(LapBackupBot)
        a=Action("road",(0,))
        b.cert_queue=[a];b.cert_turn=17;b.backup_turn=None
        v=SimpleNamespace(turn=17,actions=(a,))
        with patch.object(WinningOfferBot,"choose",return_value=a),patch("planning_lap_backup.options") as opt:
            self.assertEqual(b.choose(v),a)
            opt.assert_not_called()
