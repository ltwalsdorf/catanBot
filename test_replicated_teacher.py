from itertools import islice
import json
import unittest
from diagnose_dice_variance import dice
from fit_replicated_teacher import tape_seeds
from planning_graph_afterstate import DIM
from verify_replicated_teacher import verify


class ReplicatedTeacherTests(unittest.TestCase):
    def test_seed_grid_injective_and_repeatable(self):
        seeds=[z for s in range(13911000,13911010) for p in range(4)
               for t in range(19,136) for z in tape_seeds(s,p,t)]
        self.assertEqual(len(seeds),len(set(seeds)))
        s=tape_seeds(13911007,2,49)
        seq=lambda q:tuple(islice(dice(q),24))
        self.assertEqual(seq(s[3]),seq(s[3]))
        self.assertEqual(len({seq(q) for q in s}),6)

    def test_verify_detects_swapped_rows_and_promotion_without_qualification(self):
        rows=[]
        for i in range(2):
            for focal in range(4):
                seed=13911000+i
                tapes=tape_seeds(seed,focal,19)
                rows.append([seed,i,focal,False,[19,["confirm",[]],["cancel",[]],0.,
                    [0.]*DIM,[0.]*DIM,[[0,-1,0.]]*6,[[1,1,.5]]*6,tapes]])
        r={"counterfactual_raw":rows,"calibration_schedule":{"mixed":[13911000,2,False]},
           "fit_counts":{"fit":4,"board_held":4},"candidate":None,"decision":"reject"}
        o=verify(r)
        self.assertEqual(o["paired_rollouts"],48)
        self.assertEqual(o["discordant_winners"],48)
        self.assertEqual(o["reused_tapes"],0)
        corrupted=json.loads(json.dumps(r))
        corrupted["counterfactual_raw"][0][4][-1]=rows[1][4][-1]
        with self.assertRaises(AssertionError):verify(corrupted)


if __name__=="__main__":unittest.main()
