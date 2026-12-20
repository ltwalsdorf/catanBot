import unittest

import train_graph_proposal_strata as j


class GraphProposalStrataTest(unittest.TestCase):
    def test_partition_includes_action_kind_not_target(self):
        self.assertEqual(j.partition({"actions":[["end",[]],["road",[1]],["road",[2]]]}),"within")
        self.assertEqual(j.partition({"actions":[["end",[]],["bank",[1,2]],["road",[2]]]}),"cross")

    def test_only_one_menu_per_board_per_style(self):
        rows=[dict(seed=s,strict=strict,order=s%6,seat=k,menus={"cross":{"a":k},"within":{"a":k}})
              for strict in (False,True) for s in range(20) for k in range(4)]
        selected=j.select(rows,"fit")
        for strict in (False,True):
            cohort=[r for r in selected if r["strict"]==strict]
            self.assertEqual(len(cohort),20)
            self.assertEqual(len({r["seed"] for r in cohort}),20)
            self.assertEqual(sum(r["bucket"]=="cross" for r in cohort),10)

    def test_fixed_move_gain_alone_does_not_qualify(self):
        q=dict(total=dict(graph_edits=4,graph=73,anchor=71,fixed_graph=75,fixed_score=70,score=70,matched=70,
                          graph_first=1,graph_second=1))
        self.assertFalse(j.gate({"0":q,"1":q}))
