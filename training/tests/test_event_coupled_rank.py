import unittest
from random import Random
import training
import train_event_coupled_rank as t


class EventCoupledRankTest(unittest.TestCase):
    def test_event_uniforms_ignore_earlier_thefts(self):
        a=t.RobberyStream(Random(44),78,True)
        b=t.RobberyStream(Random(44),78,True)
        a.allowed=(5,1,0)
        a.choices(range(5),[1,2,3,0,7])
        a.allowed=b.allowed=(5,1,1)
        self.assertEqual(a.choices(range(5),[1,2,3,0,7]),b.choices(range(5),[1,2,3,0,7]))
        with self.assertRaises(ValueError):
            a.choices(range(5),[1,2,3,0,7])

    def test_sequential_wrapper_retains_exact_weighted_draws(self):
        a=t.RobberyStream(Random(75),49,False)
        b=Random(75)
        for i in range(20):
            a.allowed=(i,0,i%2)
            weights=[1,0,2,i,3]
            self.assertEqual(a.choices(range(5),weights),b.choices(range(5),weights))

    def test_only_identified_weighted_robber_draws_allowed(self):
        a=t.RobberyStream(Random(1),1,True)
        with self.assertRaises(ValueError):
            a.choices(range(5),[0,0,3,0,0])
        a.allowed=(92,0,1)
        self.assertEqual(a.choices(range(5),[0,0,3,0,0]),[2])
