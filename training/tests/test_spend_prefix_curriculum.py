from types import SimpleNamespace
import unittest
from simulator import Action
from train_spend_prefix_curriculum import align,explore,target


class SpendPrefixCurriculumTest(unittest.TestCase):
    def test_selection_is_budget_matched_and_excludes_unmatched_states(self):
        a=[dict(job=[42247000+i,i,0,False,0],case={}) for i in range(4)]
        b=[dict(job=[*r["job"][:4],1],case={"some":1}) for r in a]
        for i in (0,1,3):
            a[i]["case"]={"present":1}
        b[3]["case"]=None
        only,mixed=align(a,b)
        self.assertEqual(only,[a[0],a[1]])
        self.assertEqual(mixed,[a[0],b[1]])

    def test_prefix_policies_have_distinct_preferences_and_protect_point(self):
        a,road,buy,city=(Action(x) for x in ("end","road","buy","city"))
        v=SimpleNamespace(phase="main",offer=None,seat=0,scores=(4,5,4,4),actions=(a,road,buy))
        bot=SimpleNamespace(score=lambda v,a:0)
        self.assertEqual(explore(bot,v,a,1),a)
        self.assertEqual(explore(bot,v,a,2),buy)
        self.assertEqual(explore(bot,v,city,1),city)

    def test_label_is_a_paired_terminal_difference(self):
        self.assertEqual(target({"rollouts":[[[0,67],[1,63]],[[1,62],[1,60]]]}),.5)
