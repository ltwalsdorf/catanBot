import unittest
from fit_behavior_filter import coverage,divergence,population
from simulator import Action

class BehaviorFilterTests(unittest.TestCase):
    def test_bound_counts_unique_games_by_champion_outcome(self):
        rows=[["mixed",i,0,0,i>=5,30,{"bot":[1,2,"main",["bank",[0,1]],["end",[]]]}
              if i in (0,1,5) else {}] for i in range(10)]
        o=coverage(rows,"bot")
        self.assertEqual(o["upside_games"],2)
        self.assertEqual(o["downside_games"],1)
        self.assertEqual(o["first_changes"],3)
        self.assertEqual(o["max_in_sample_lift"],.2)
        self.assertEqual(o["first_phase"],{"main":3})

    def test_changed_arguments_are_executed_differences(self):
        a=Action("settlement",(14,));b=Action("settlement",(15,))
        self.assertEqual(divergence([Action("roll"),a],[Action("roll"),b]),1)
        self.assertIsNone(divergence([Action("roll"),a],[Action("roll"),a]))

    def test_all_profiles_preserve_exact_winning_parameters(self):
        import json
        from pathlib import Path
        d=json.loads((Path(__file__).resolve().parents[2]/"experiments"/"challengers/088/challenger-88-economy-router.json").read_text())["incumbent_config"]
        out=population(d)
        self.assertEqual(len(out),18)
        for n,c in out:
            self.assertEqual(c["winning_offer"],d["winning_offer"])
            self.assertEqual(c["commit_finish"],d["commit_finish"])
            self.assertNotEqual(c,d)
