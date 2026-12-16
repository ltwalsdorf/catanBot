from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from planning_counter_flex import BargainBook,configure,menu,select
from simulator import Action,Event,Offer

class TestCounterFlex(TestCase):
    def test_public_affordability_and_actual_confirm_distinct(self):
        orig=Offer(0,1,(2,0,0,0,0),(0,1,0,0,0))
        q=Offer(1,0,orig.take,orig.give)
        book=BargainBook(2)
        def ev(k,*d):return Event(k,d)
        chain=[ev("offer",orig),ev("counter",q)]
        book.observe([*chain,ev("accept",0),ev("cancel",0)],lambda *_:0.)
        self.assertEqual(book.estimate(0,"seat"),(.5,0))
        book.observe([*chain,ev("reject",0)],lambda *_:0.)
        self.assertEqual(book.estimate(0,"seat"),(1/3,1))
        book.observe([*chain,ev("accept",0),ev("trade",q)],lambda *_:0.)
        self.assertEqual(book.estimate(0,"seat"),(.5,2))
        self.assertAlmostEqual(book.estimate(0,"pooled")[1],2/3)

    def test_probably_unaffordable_rejection_not_in_book(self):
        orig=Offer(0,1,(1,0,0,0,0),(0,1,0,0,0))
        q=Offer(1,0,orig.take,(0,0,0,2,0))
        book=BargainBook(2)
        book.observe([Event("offer",(orig,)),Event("counter",(q,)),Event("reject",(0,))],lambda *_:.05)
        self.assertEqual(book.estimate(0,"seat"),(.5,0))

    def test_fallback_is_only_useful_fair_same_card_with_safe_reply(self):
        orig=Offer(0,1,(1,0,0,0,0),(0,1,1,0,0))
        a=Action("counter",(0,(0,1,0,0,0),(0,0,0,2,0)))
        v=SimpleNamespace(turn=0,seat=1,phase="main",offer=orig,scores=(4,4,4,4),
            hand=(1,1,1,0,0),actions=(Action("counter"),))
        bot=SimpleNamespace(last_certificate=False,last_winning_quote=False,
            own_value=lambda *args:.5,rival_terms=lambda *args,**kw:(.8,0.),
            tracker=SimpleNamespace(afford_probability=lambda *a:.01))
        with patch("planning_counter_flex.possible_builds",return_value=()):
            rows=menu(bot,v,a,False)
            self.assertEqual([x.args for x,_ in rows],[(0,(0,1,0,0,0),(1,0,0,0,0))])
            book=BargainBook(1)
            book.rows[0].extend([(0,1.,0.)]*4)
            self.assertNotEqual(select(a,rows,book,"seat",.23),a)
            self.assertEqual(select(a,rows,book,"pooled",.23),a)
            self.assertEqual(menu(bot,v,a,True),())
            v.scores=(8,4,4,4)
            self.assertEqual(menu(bot,v,a,False),())
        with self.assertRaises(ValueError):configure({"mode":"seat","weight":True})
