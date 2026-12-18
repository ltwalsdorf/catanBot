import unittest
from pathlib import Path
from hashlib import sha256

import training
import train_recent_pooled_economic_rank as t


class RecentPooledEconomicRankTest(unittest.TestCase):
    def test_pinned_corpus_is_only_the_common_fit_bands_and_directions(self):
        sim=sha256(Path("simulator.py").read_bytes()).hexdigest()
        graph="0815dbf9c454194f79cc52c43ffca22fc1beced95c7557305b807804ff7de054"
        rows,boards=t.corpus(sim,graph)
        self.assertEqual(len(rows),192)
        self.assertEqual(len(boards),600)
        self.assertEqual({x["direction"] for x in rows},set(t.DIRS))
        self.assertTrue(all(len(x["pairs"])==4 for x in rows))
        self.assertEqual(t.fit(rows,"single")["fit_positions"],48)
        self.assertEqual(t.fit(rows,"pooled")["fit_positions"],192)
        self.assertEqual(t.fit(rows,"balanced")["fit_positions"],192)
        self.assertTrue(all(x["seed"]%100000<48000 for x in rows))

    def test_small_coverage_refuses_held_labeling(self):
        self.assertEqual(t.schedule([]),({},[]))
