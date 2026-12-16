import unittest
from types import SimpleNamespace
from unittest.mock import patch
from planning_neural_purchase import DIM,WIDTH,NeuralPurchaseBot,predict,read_net
from planning_winning_offer import WinningOfferBot
from simulator import Action

def net():
    return {"family":"multitask","center":[0.]*DIM,"scale":[1.]*DIM,
        "hidden":[[.2]*DIM for _ in range(WIDTH)],"bias":[.01]*WIDTH,
        "terminal":[.1]*WIDTH,"floor":.05}

class NeuralPurchaseTests(unittest.TestCase):
    def test_validates_finite_exact_dims(self):
        for key,value in (("hidden",[[.2]*DIM]),("floor",float("nan")),("scale",[0.]*DIM)):
            with self.subTest(key=key),self.assertRaises(ValueError):
                read_net({**net(),key:value})

    def test_pair_is_antisymmetric_and_zero_if_same(self):
        n=read_net(net())
        x,y=[0.]*DIM,[1.]*DIM
        px,py=predict(n,x),predict(n,y)
        self.assertNotEqual(px,py)
        self.assertEqual(px-py,-(py-px))
        self.assertEqual(px-predict(n,x),0.)

    def test_protected_cert_continuation_and_quote_bypass_net(self):
        old=Action("end")
        with patch.object(WinningOfferBot,"__init__",return_value=None):
            bot=NeuralPurchaseBot(offer=(3,.12),net=net())
        with patch.object(WinningOfferBot,"choose",return_value=old),patch("planning_neural_purchase.candidates") as cand:
            v=SimpleNamespace(phase="main",seat=0,scores=(8,5,5,5),offer=None)
            for q,cert,quote in (((old,),(),()),((),(old,),()),((),(),(old,))):
                bot.cert_queue=q;bot.last_certificate=cert;bot.last_winning_quote=quote
                self.assertEqual(bot.choose(v),old)
            cand.assert_not_called()
