"""Counterfactual rival behavior must retain the actors and their observations."""
import unittest
from types import SimpleNamespace
import training
from diagnose_project_trade_crossover import change_rivals,inject,summarize
from simulator import Action,Offer,Event
from train_discard_horizon import Conservative


class Observer:
    def __init__(self):
        self.views=[]
    def observe(self,v):
        self.views.append(v)


class CrossoverTests(unittest.TestCase):
    def test_switch_keeps_identity_and_rebinds_observation(self):
        seats=[Observer() for _ in range(4)]
        offsets=[0,5,8,12]
        s=SimpleNamespace(bots=list(seats),offsets=offsets)
        change_rivals(s,1,True)
        self.assertIs(s.bots[1],seats[1])
        self.assertIs(s.offsets,offsets)
        for i,b in enumerate(s.bots):
            if i!=1:
                self.assertIsInstance(b,Conservative)
                self.assertIs(b.bot,seats[i])
        for i,f in s.observers:f(i)
        change_rivals(s,1,False)
        self.assertEqual(s.bots,seats)
        for i,f in s.observers:f(i+4)
        self.assertEqual([b.views for b in seats],[[i,i+4] for i in range(4)])

    def test_trade_counts_respect_exact_eight_turn_window(self):
        g=SimpleNamespace(offer=Offer(0,1,(1,0,0,0,0),(0,1,0,0,0)),events=[],turn=15)
        s=SimpleNamespace(game=g,advance=lambda a:g.events.append(Event("trade",(g.offer,))))
        c=[0]*4
        inject(s,Action("confirm"),0,16,c)
        self.assertEqual(c,[1,0,0,0])
        g.turn=16
        inject(s,Action("confirm"),0,16,c)
        self.assertEqual(c,[1,0,0,0])

    def test_effect_is_same_state_difference_of_differences(self):
        y=[[[0,0,0,0,0],[1,0,0,0,0]],[[1,0,0,0,0],[0,0,0,0,0]]]
        rows=[dict(seed=1,strict_source=s,goal="city",position={"outcomes":[y]*4})
              for s in (False,True)]
        result=summarize(rows)
        for r in result.values():
            for half in r["tape_halves"]:
                self.assertEqual(half["move_effect"][0][0],2)
                self.assertEqual(half["move_effect"][1][0],-2)
                self.assertEqual(half["strict_minus_ordinary"][0],-4)


if __name__=="__main__":
    unittest.main()
