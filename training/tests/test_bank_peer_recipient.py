import unittest
from simulator import bundle
from train_bank_peer_recipient import rival_projection


class PeerRecipientProjectionTests(unittest.TestCase):
    def test_gain_probability_conditions_on_affordable_party(self):
        guesses={(0,0,0,3,2):.5,(2,0,0,0,3):.5}
        self.assertEqual(rival_projection(guesses,bundle([4]),bundle([3]),("city",)),
                         [.5,1.,0.])

    def test_no_gain_without_public_build_geometry(self):
        guesses={(0,0,0,3,2):1.}
        self.assertEqual(rival_projection(guesses,bundle([4]),bundle([3]),()),[1.,0.,0.])
        self.assertEqual(rival_projection({},bundle([4]),bundle([3]),("city",)),[0.,0.,0.])
