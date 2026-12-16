import json
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from planning_graph_phase import ARCH,BUCKETS,GraphPhaseBot,bucket,policy
from planning_graph_student import GraphStudentBot
from simulator import Action

class GraphPhaseTests(TestCase):
    def config(self):
        return {**json.loads(Path("experiments/challengers/155/challenger-155-graph-student.json").read_text())["fit_configs"]["relation-low"],
                "architecture":ARCH,"graph_phases":["main_road"]}

    def test_phase_filter_restores_exact_anchor(self):
        old=Action("road",(1,));new=Action("road",(2,))
        b=policy(1,0,self.config())
        self.assertIsInstance(b,GraphPhaseBot)
        def choose(self,v):
            self.student_info=(old,new,.13,2)
            return new
        with patch.object(GraphStudentBot,"choose",choose):
            self.assertEqual(b.choose(SimpleNamespace(phase="setup_road")),old)
            self.assertEqual(b.student_info[:2],(old,old))
            self.assertEqual(b.choose(SimpleNamespace(phase="main")),new)

    def test_no_unknown_or_duplicate_phases(self):
        for phases in ([], ["bad"], ["main_road","main_road"]):
            with self.assertRaises(ValueError):
                policy(1,0,{**self.config(),"graph_phases":phases})

    def test_phase_assignment_balances_each_order_and_seat(self):
        from collections import Counter
        c=Counter((BUCKETS[(i//6+p)%4],p,i%6) for i in range(48) for p in range(4))
        self.assertEqual(len(c),96)
        self.assertEqual(set(c.values()),{2})
