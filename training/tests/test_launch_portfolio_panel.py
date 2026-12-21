from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from simulator import Action
import validate_launch_portfolio as job


class LaunchPortfolioPanelTest(unittest.TestCase):
    def test_frozen_board_counts_disjoint_and_balanced(self):
        seen=set()
        for i in range(job.SHARDS):
            ks=job.keys(i)
            self.assertFalse(seen.intersection(ks))
            seen.update(ks)
            self.assertEqual(set(Counter((m,p,o) for m,_,p,o in ks).values()),{7})
        self.assertEqual(Counter(m for m,_,_,_ in seen),dict(ordinary=1008,strict=1008))
        boards={s for _,s,_,_ in seen}
        self.assertEqual(len(boards),504)
        for offset in (0,2000):
            self.assertTrue(boards.isdisjoint(range(job.probe.SEED+offset,job.probe.SEED+offset+job.probe.BOARDS)))

    def test_forward_only_when_focal_first_settlement(self):
        first=Action("settlement",(0,))
        new=Action("settlement",(2,))
        bot=SimpleNamespace(choose=lambda v:first)
        v=SimpleNamespace(seat=2,phase="setup_settlement",buildings=(),actions=(first,new))
        sim=SimpleNamespace(decision=lambda:(bot,v))
        with patch.object(job,"locked",return_value=False),              patch.object(job.probe,"capture",return_value={"actions":[[0],[2]]}) as capture:
            self.assertEqual(job.choice(sim,2,True)[0],new)
            self.assertEqual(job.choice(sim,1,True),(first,None))
            self.assertEqual(job.choice(sim,2,False),(first,None))
            v.buildings=((2,1),)
            self.assertEqual(job.choice(sim,2,True),(first,None))
            capture.assert_called_once()

    def test_rejects_illegal_proposer_output(self):
        a=Action("settlement",(0,))
        v=SimpleNamespace(seat=2,phase="setup_settlement",buildings=(),actions=(a,))
        sim=SimpleNamespace(decision=lambda:(SimpleNamespace(choose=lambda v:a),v))
        with patch.object(job,"locked",return_value=False),              patch.object(job.probe,"capture",return_value={"actions":[[0],[2]]}),              self.assertRaises(ValueError):
            job.choice(sim,2,True)
