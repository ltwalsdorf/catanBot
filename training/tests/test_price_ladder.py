from types import SimpleNamespace as N
from unittest import TestCase
from planning_price_ladder import WIDTH,prices,read
from simulator import Action,Offer,bundle
from train_price_ladder import direct

def e(kind,*data):
    return N(kind=kind,data=data)

class PriceLadderTest(TestCase):
    def setUp(self):
        self.g=bundle([0]);self.t=bundle([1]);self.offer=Action("offer",(1,self.g,self.t))
        self.original=Offer(0,*self.offer.args)

    def test_separate_later_trade_to_same_recipient(self):
        events=[e("offer",self.original),e("reject",1),e("offer",self.original),e("accept",1),
                e("trade",self.original)]
        self.assertEqual(direct(events,0,self.offer),[0,0,0])

    def test_confirmed_counter_not_exact_and_real_net(self):
        reply=Offer(1,0,bundle([1,1]),self.g)
        ev=[e("offer",self.original),e("counter",reply),e("accept",0),e("trade",reply)]
        self.assertEqual(direct(ev,0,self.offer),[1,0,1])
        self.assertEqual(direct(ev,0,Action("end")),[0,0,0])

    def test_accept_then_cancel_has_no_transfer(self):
        ev=[e("offer",self.original),e("accept",1),e("cancel",0)]
        self.assertEqual(direct(ev,0,self.offer),[0,0,0])

    def test_ladder_keeps_partner_and_sold_card(self):
        rival=bundle([1,1,2])
        bot=N(beliefs=lambda p:{rival:1.},own_value=lambda v,p,g,t:sum(t))
        v=N(hand_sizes=[5,3,0,0])
        orig=Action("offer",(1,self.g,bundle([1,1])))
        options=prices(bot,v,orig)
        self.assertEqual([sum(x.args[2])-2 for x in options],[-1,1])
        for op in options:
            self.assertEqual(op.args[:2],orig.args[:2])
            self.assertEqual(op.args[2][0],0)
        self.assertEqual(prices(bot,v,Action("offer",(None,self.g,self.t))),[])

    def test_model_config_valid_and_checked(self):
        self.assertEqual(read({"weights":[0.]*WIDTH,"margin":0.02,"skip":True})[-1],True)
        with self.assertRaises(ValueError):read({"weights":[0.]*WIDTH,"margin":0.02,"skip":1})
        with self.assertRaises(ValueError):read({"weights":[0.]*WIDTH,"margin":float("nan"),"skip":True})
