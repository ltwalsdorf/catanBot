import unittest
from itertools import combinations
from math import exp,prod
from types import SimpleNamespace
from planning_deck_age import PurchaseLedger,probability
from simulator import Event

class DeckAgeTests(unittest.TestCase):
    def test_assignment_probabilities_match_exact_enumeration(self):
        d,k,ages=5,3,(0,1,3,4)
        bias,slope=-.4,.6
        weighted=[]
        for subset in combinations(range(d+len(ages)),k):
            w=prod(exp(bias+slope*ages[j-d]) for j in subset if j>=d)
            weighted.append((0 in subset,w))
        self.assertAlmostEqual(probability(d,k,ages,bias,slope),
                               sum(y*w for y,w in weighted)/sum(w for _,w in weighted))
        self.assertAlmostEqual(probability(d,k,ages,0.,0.),k/(d+len(ages)))
        self.assertLess(probability(d,k,ages,0.,.5),probability(d,k,ages,0.,0.))
        self.assertEqual(probability(1,0,(),0.,.5),0.)
        self.assertEqual(probability(1,2,(1,),0.,.5),1.)

    def test_observable_purchases_and_fifo_eligible_plays(self):
        led=PurchaseLedger()
        led.observe([Event("buy",(1,)),Event("turn",(1,)),Event("buy",(1,)),
                     Event("turn",(2,)),Event("development",(1,"knight")),
                     Event("turn",(3,)),Event("turn",(0,)),Event("turn",(1,))])
        v=SimpleNamespace(seat=0,turn=5,development_sizes=(0,1,0,0),
                          development=(),development_remaining=23)
        self.assertEqual(led.snapshot(v),(23,5,(1,)))
        v.development_sizes=(0,0,0,0)
        self.assertIsNone(led.snapshot(v))
        led.observe([Event("development",(2,"knight"))])
        self.assertFalse(led.valid)
