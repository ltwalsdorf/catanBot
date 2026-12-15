from itertools import combinations
from math import exp,prod
from types import SimpleNamespace
import unittest

from planning_deck_age import PurchaseLedger
from planning_joint_hidden_points import marginals,snapshot,menu


class JointHiddenPointTests(unittest.TestCase):
    def test_multiplayer_marginals_match_all_assignments(self):
        d,k,ages,b,s=2,3,((),(0,3),(1,),(2,4)),.75,.8
        slots=[(-1,1.)]*d+[(i,exp(b+s*a)) for i,row in enumerate(ages) for a in row]
        totals=[[0.]*(k+1) for _ in range(4)]
        mass=0.
        for selected in combinations(slots,k):
            w=prod(x for _,x in selected)
            mass+=w
            for i in range(4):
                totals[i][sum(j==i for j,_ in selected)]+=w
        for values,weights in zip(marginals(d,k,ages,b,s),totals):
            for v,w in zip(values,weights):
                self.assertAlmostEqual(v,w/mass)
        a=marginals(d,k,ages,b,s)
        swapped=marginals(d,k,((),ages[3],ages[2],ages[1]),b,s)
        self.assertEqual(a[1],swapped[3])
        self.assertEqual(a[3],swapped[1])

    def test_exhausted_deck_preserves_five_total_points(self):
        ages=((),(0,1),(2,3),(1,4,5))
        p=marginals(0,4,ages,.75,.8)
        self.assertAlmostEqual(sum(sum(n*x for n,x in enumerate(row)) for row in p),4.)
        self.assertEqual(p[0][0],1.)

    def test_public_scope_and_proof_guard(self):
        a=PurchaseLedger()
        v=SimpleNamespace(turn=0,development_remaining=25,development_sizes=(0,0,1,0),
                          seat=0,development=())
        self.assertIsNone(snapshot(a,v))
        self.assertEqual(menu(None,None,None,True),())
