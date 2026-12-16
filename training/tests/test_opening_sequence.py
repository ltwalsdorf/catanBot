from collections import namedtuple
from types import SimpleNamespace
from unittest import TestCase
from math import comb

from board import TOUCHES
from planning_opening_sequence import configure,milestone,menu,roll_profile,select
from simulator import Action

class TestOpeningSequence(TestCase):
    def test_joint_never_reuses_road_cards(self):
        dist=(((0,0,0,0),36),)
        self.assertEqual(milestone((1,1,1,1),dist),(0.,0.))
        self.assertEqual(milestone((2,2,1,1),dist),(1.,1.))

    def test_positive_correlation_matches_exact_two_windows(self):
        dist=(((0,0,0,0),18),((1,1,0,0),18))
        j,p=milestone((0,0,1,1),dist)
        late=sum(comb(8,k) for k in range(2,9))/256
        j0=late-(1/16)*sum(comb(4,k) for k in range(2,5))/16
        self.assertAlmostEqual(j,j0)
        self.assertAlmostEqual(p,15/16*late)
        self.assertGreater(j,p)

    def test_second_site_grants_cards_only_there(self):
        x=0;y=next(i for i,t in enumerate(TOUCHES) if not set(t).intersection(TOUCHES[x]))
        t,u=TOUCHES[x][0],TOUCHES[y][0]
        r=[None]*19;n=[0]*19
        r[t]=0;r[u]=1;n[t]=5;n[u]=5
        B=namedtuple("B","resources numbers")
        h,p=roll_profile(B(tuple(r),tuple(n)),x,y)
        self.assertEqual(h,(0,1,0,0))
        self.assertEqual(dict(p)[(1,1,0,0)],4)

    def test_respects_phase_and_proofs(self):
        a=Action("settlement",(1,));b=Action("settlement",(2,))
        obj=SimpleNamespace(last_certificate=False,last_winning_quote=False)
        v=SimpleNamespace(phase="main")
        self.assertEqual(menu(obj,v,a,False,"joint"),())
        self.assertEqual(menu(obj,v,a,True,"joint"),())
        self.assertEqual(select(a,((b,-1,1),),2),b)
        self.assertEqual(select(a,((b,-1,1),),0),a)
        with self.assertRaises(ValueError):configure({"mode":"joint","weight":True})
