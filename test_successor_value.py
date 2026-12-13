from copy import deepcopy
from random import Random
from unittest import TestCase
from planning_successor_value import configure,vector,successor,FEATURES,KINDS
from planning_certified_finish import initial,score
from simulator import Action,Game

class TestSuccessorValue(TestCase):
    def test_load_checks(self):
        good=dict(weights=[0.]*len(FEATURES),floor=.065,scope="all")
        self.assertEqual(configure(good)[1],.065)
        for change in ({"scope":"bogus"},{"weights":[]},{"floor":float("nan")}):
            with self.assertRaises(ValueError):configure({**good,**change})

    def test_real_engine_agrees_on_successor_resources(self):
        rng=Random(10)
        seen=set()
        for i in range(12):
            g=Game(12167000+i)
            while g.phase.startswith("setup"):
                g.step(rng.choice(g.legal_actions()))
            g.dice=iter([8])
            g.step(Action("roll"))
            self.assertEqual(g.phase,"main")
            h=g.players[g.active].cards
            for r in range(5):
                g.bank[r]-=5-h[r]
                h[r]=5
            g.check_invariants()
            v=g.view();root=initial(v)
            for a in v.actions:
                if not a.kind in KINDS:continue
                seen.add(a.kind)
                b=deepcopy(g)
                b.step(a);b.check_invariants()
                state=successor(root,v,a)
                self.assertEqual(state.hand,tuple(b.players[v.seat].cards))
                self.assertEqual(state.bank,tuple(b.bank))
                self.assertEqual(state.buildings,tuple(b.buildings))
                self.assertEqual(state.roads,tuple(b.roads))
                if a.kind!="buy":self.assertEqual(score(state,v.seat),b.score(v.seat,True))
                values=vector(v,root,a)
                self.assertEqual(len(values),len(FEATURES))
                self.assertTrue(all(-10<x<10 for x in values))
        self.assertTrue({"end","bank","buy","road","city"}<=seen)
