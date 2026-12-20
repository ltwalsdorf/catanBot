import unittest
from simulator import Action

from train_incoming_response_rank import branch as terminal_only
import train_offer_public_race_rank as job


class TradeRaceTest(unittest.TestCase):
    def test_public_race_keeps_participant_fixed(self):
        self.assertEqual(job.signals([1,16,1,0,15,1,1,2]),(1,.5,-.5))
        self.assertEqual(job.signals([0,16,0,1,15,1,2,-1]),(0,1,1))

    def test_actual_incoming_menu_and_checkpoint_replay(self):
        init,_=job.setup()
        job.core.core.init(*init)
        for keys in job.jobs("fit")[:50]:
            r=job.trace(keys)
            if r["menus"]:
                break
        else:
            self.fail("Expected an actual off-turn offer")
        p=next(iter(r["menus"].values()))
        record={**{k:r[k] for k in job.KEYS},"position":p}
        b=Action(p["actions"][1][0])
        state,_,a=job.trace(keys,p)
        t=job.design.tapes(record,1)[0]
        m=p["offer"][0]
        self.assertEqual(m,p["turn"]%4)
        self.assertEqual(len(p["x"]),35)
        final=job.label((record,1))["position"]["rollouts"][0]
        for move,z in zip((a,b),final,strict=True):
            old,closed=terminal_only(state,job.memory(state),move,t,r["seat"])
            self.assertEqual(z[:3],[*old,closed])
            self.assertEqual(z[4],min(z[1],p["turn"]+(keys[2]-m)%4+1))

    def test_matching_equal_edit_budget(self):
        r=[dict(strict=s,position=dict(x=[1,i],tapes=[0],rollouts=[
            [[int(i<0),20,0,0,16,1,0,0],[int(i>0),20,1,0,16,1,1,0]]]))
           for s in (False,True) for i in (1,-1)]
        for d in job.metrics(r,job.fit(r)).values():
            self.assertEqual(d["terminal_matched_edits"],d["race_edits"])
            self.assertEqual(d["own_matched_edits"],d["race_edits"])
