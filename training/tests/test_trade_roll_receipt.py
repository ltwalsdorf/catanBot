from unittest import TestCase
from audit_trade_roll_recipient import Receipt,summary
from simulator import Action,Game

class ReceiptTest(TestCase):
    def test_canceled_even_after_accept_is_not_a_transfer(self):
        self.assertEqual(self.fixture("cancel")["cancel"],1)
        self.assertEqual(self.fixture("cancel")["confirmed"],0)

    def test_exact_confirm_credits_edited_recipient(self):
        got=self.fixture("confirm")
        self.assertEqual(got["confirmed"],1)
        self.assertEqual(got["edited_confirmed"],1)

    def fixture(self,final):
        g=Game(141);g.phase="main";p=0
        give=(0,1,0,0,0);take=(1,0,0,0,0)
        a=Action("offer",(1,give,take))
        g.transfer(None,0,give);g.transfer(None,1,take)
        r=Receipt()
        for m in (a,Action("accept"),Action(final)):
            r.open(g,m,p,(Action("offer",(2,give,take)),a))
            b=r.advance(g,p,m);g.step(m);r.after(g,p,m,b)
        r.tag_build(g)
        return summary([dict(winner=0,seat=0,rows=r.rows)])
