from itertools import permutations
import unittest

from planning_quote_evidence import QuoteTracker
from simulator import Game, Action, ZERO, bundle


class QuoteEvidenceTests(unittest.TestCase):
    def test_broadcast_rejection_then_acceptance_filters_actual_actor(self):
        g=Game(9121);g.phase="main"
        wood,brick,wheat=(bundle([i]) for i in (0,1,3))
        true=(wood,brick,wheat,ZERO)
        for player,hand in zip(g.players,true):
            player.cards[:]=hand
        g.bank[:]=[19-sum(h[i] for h in true) for i in range(5)]
        trackers=[QuoteTracker(3,k) for k in ("offer","both")]
        for tr in trackers:
            tr._weights={(*q,ZERO):1/6 for q in permutations((wood,brick,wheat))}
        seen=0
        def apply(a):
            nonlocal seen
            g.step(a)
            obs,=g.resource_views(seen,(3,))
            seen=len(g.events)
            for tr in trackers:
                tr.update(obs)
                self.assertGreater(tr.joint_probability(tuple(tuple(p.cards) for p in g.players)),0)
        apply(Action("offer",(None,wood,wheat)))
        self.assertEqual([len(tr._weights) for tr in trackers],[2,2])
        apply(Action("reject"))
        self.assertEqual([len(tr._weights) for tr in trackers],[2,2])
        self.assertEqual(g.actor,2)
        apply(Action("accept"))
        self.assertEqual([len(tr._weights) for tr in trackers],[2,1])
        self.assertEqual(trackers[1].informative_accept,1)
        self.assertEqual(tuple(g.players[2].cards),wheat)
        apply(Action("confirm"))
        self.assertEqual([len(tr._weights) for tr in trackers],[1,1])
        self.assertEqual(tuple(g.players[2].cards),wood)
