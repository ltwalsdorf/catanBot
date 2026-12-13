from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from planning_trade_commit_value import CommitValueBot,FEATURES,YES,NO,configure,encode
from planning_winning_offer import WinningOfferBot
from simulator import Offer,bundle

BASE=dict(weights=[-1]+[0]*(len(FEATURES)-1),floor=.1,mode="veto")

def position():
    offer=Offer(0,1,bundle([0]),bundle([4]))
    return SimpleNamespace(offer=offer,seat=0,turn=0,phase="main",actions=(YES,NO),
      hand=(1,0,1,0,0),hand_sizes=(2,2,0,0),scores=(5,6,3,3),bank=(18,19,18,19,18),
      development_remaining=15,board=None,buildings=(),robber=-1)

class TestTradeCommitValue(TestCase):
    def test_checkpoint_rejects_bad_data(self):
        self.assertEqual(configure(BASE)[1],.1)
        for z in ({"floor":False},{"weights":[False]*len(FEATURES)},{"floor":1},
                  {"weights":[float("inf")]*len(FEATURES)},{"mode":"other"}):
            with self.assertRaises(ValueError):configure({**BASE,**z})

    def test_posterior_conditions_on_affording_payment(self):
        v=position()
        fake=SimpleNamespace(beliefs=lambda p:{(0,0,1,0,1):.3,(1,0,1,0,0):.7})
        with patch("planning_trade_commit_value.production",return_value=((.2,)*5,)*4), \
             patch("planning_trade_commit_value.possible_builds",return_value=("settlement","city")):
            f=encode(fake,v)
            self.assertEqual(len(f),len(FEATURES))
            self.assertAlmostEqual(f[21],.3)
            self.assertAlmostEqual(f[2],0.)
            fake.beliefs=lambda p:{(0,1,1,0,0):1.}
            self.assertIsNone(encode(fake,v))

    def test_veto_does_not_override_certificate_or_own_point(self):
        b=object.__new__(CommitValueBot)
        b.commit_value=configure(BASE)
        b.cert_queue=()
        b.last_certificate=()
        b.last_winning_quote=()
        b.exposed=0
        v=position()
        x=[0.]*len(FEATURES);x[0]=1.
        with patch.object(WinningOfferBot,"choose",return_value=YES), \
             patch("planning_trade_commit_value.encode",return_value=x):
            self.assertEqual(b.choose(v),NO)
            x[6]=1
            self.assertEqual(b.choose(v),YES)
            x[6]=0
            b.last_certificate=(YES,)
            self.assertEqual(b.choose(v),YES)
            b.last_certificate=();v.actions=(NO,)
            self.assertEqual(b.choose(v),YES) # mock base deliberately illegal; no override
