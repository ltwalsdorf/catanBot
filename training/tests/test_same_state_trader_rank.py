import unittest

from run import Simulation
import train_same_state_trader_rank as job


class Bot:
    def __init__(self):
        self.seen=[]

    def observe(self,view):
        self.seen.append(view)


class SameStateTraderTest(unittest.TestCase):
    def test_switch_clones_and_rebinds_observers_without_changing_game(self):
        s=Simulation(5,[Bot() for _ in range(4)],resource_observers=True)
        s.bots[2].seen.append("prior")
        t=job.switch(s,1,True)
        self.assertEqual(t.game.view(),s.game.view())
        self.assertEqual(t.observer_seats,(0,1,2,3))
        self.assertIs(t.observers[2][1].__self__,t.bots[2])
        self.assertIsInstance(t.bots[2],job.core.core.Conservative)
        self.assertNotIsInstance(t.bots[1],job.core.core.Conservative)
        t.bots[2].observe("new")
        self.assertEqual(s.bots[2].seen,["prior"])
        u=job.switch(t,1,False)
        self.assertIs(u.observers[2][1].__self__,u.bots[2])
        self.assertEqual(u.bots[2].seen,["prior","new"])

    def test_separate_heads_do_not_confuse_wins_with_direction(self):
        p=dict(x=[0.]*12,rollouts=[[[[0,22],[1,21]],[[1,20],[0,22]]]])
        h=job.fit_heads([dict(position=p)])
        self.assertGreater(h["ordinary"]["weights"][0],0)
        self.assertLess(h["conservative"]["weights"][0],0)
        self.assertEqual(h["mean"]["weights"][0],0)
