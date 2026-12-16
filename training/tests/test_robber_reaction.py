import json
from pathlib import Path
import unittest

from planning_robber_reaction import Ledger,RobberReactionBot,policy,settings
from simulator import Event
from train_robber_reaction import candidates


class RobberReactionTest(unittest.TestCase):
    def test_public_robber_with_no_victim_counts_and_episode_only_once(self):
        l=Ledger(0)
        l.observe([Event("robber",(0,3)),Event("steal",(0,2)),Event("stolen_resource",(0,2,4),(0,2))])
        l.observe([Event("turn",(1,)),Event("robber",(1,3))])
        l.observe([Event("robber",(2,4)),Event("steal",(2,0))])
        l.observe([Event("robber",(2,5)),Event("steal",(2,0))])
        self.assertEqual((l.counts[1,False],l.hits[1,False]),(1,0))
        self.assertEqual((l.counts[2,True],l.hits[2,True]),(1,1))
        self.assertEqual((l.counts[2,False],l.hits[2,False]),(1,1))
        self.assertIsNone(l.model(2))

    def test_expired_episode_is_calm(self):
        l=Ledger(0)
        l.observe([Event("robber",(0,3)),Event("steal",(0,2))])
        for n in range(13):l.observe([Event("turn",(n%4,))])
        l.observe([Event("robber",(2,4)),Event("steal",(2,0))])
        self.assertEqual((l.counts[2,False],l.hits[2,False]),(1,1))
        self.assertEqual(l.counts[2,True],0)

    def test_partial_pool_and_lower_rate_is_not_forced_positive(self):
        l=Ledger(0)
        l.counts[2,False]=5
        l.hits[2,False]=4
        l.counts[2,True]=4
        baseline,q,h=l.model(2)
        self.assertGreater(q,h)
        self.assertGreater(baseline,0.)

    def test_checkpoint(self):
        champ=json.loads(Path("docs/models/planning-robust-evolution-70.json").read_text())
        cfg=candidates(champ)["weight-10-history"]
        self.assertIs(type(policy(1,0,cfg)),RobberReactionBot)
        for c in ({},{"history":True,"weight":float("nan")},{"history":0,"weight":2}):
            with self.assertRaises(ValueError):settings(c)
