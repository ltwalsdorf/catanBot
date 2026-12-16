from unittest import TestCase
from simulator import Offer,Event,ResourceObservation,ZERO
from planning_rejection_belief import configure,features,likelihood,RejectionTracker
from resource_tracker import ResourceTracker

WOOD=(1,0,0,0,0)
BRICK=(0,1,0,0,0)
WHEAT=(0,0,0,1,0)
W=(1.,-3.,0.,0.,0.,0.,0.,0.,0.)
H1=(WHEAT,WOOD,BRICK,ZERO)
H2=(WHEAT,BRICK,WOOD,ZERO)

def obs(*events):
    return ResourceObservation(0,WHEAT,(1,1,1,0),(18,18,19,18,19),events)

class RejectionBeliefTests(TestCase):
    def tracker(self,s=1.):
        t=RejectionTracker(0,s,W);t._weights={H1:.5,H2:.5}
        return t

    def test_reject_keeps_every_legal_hand_and_conserves_cards(self):
        t=self.tracker()
        t.update(obs(Event("offer",(Offer(0,1,WHEAT,WOOD),))))
        t.update(obs(Event("reject",(1,))))
        self.assertGreater(t.joint_probability(H2),.5)
        self.assertGreater(t.joint_probability(H1),0.)
        self.assertAlmostEqual(sum(t._weights.values()),1.)
        self.assertEqual(set(t._weights),{H1,H2})
        self.assertEqual(t.informative_rejections,1)

    def test_broadcast_second_reject_targets_actual_new_responder(self):
        t=self.tracker()
        t.update(obs(Event("offer",(Offer(0,1,WHEAT,WOOD),))))
        t.update(obs(Event("reject",(1,))))
        t.update(obs(Event("reject",(2,))))
        self.assertAlmostEqual(t.joint_probability(H1),.5)
        self.assertEqual(t.rejections,2)

    def test_zero_strength_and_abort_restore_expected_reference_behavior(self):
        t=self.tracker(0.);base=ResourceTracker(0);base._weights={H1:.5,H2:.5}
        o=obs(Event("offer",(Offer(0,1,WHEAT,WOOD),)))
        for v in (o,obs(Event("reject",(1,))),obs(Event("cancel",(0,)))):
            base.update(v);t.update(v)
        self.assertEqual(t._weights,base._weights)
        t=self.tracker()
        for v in (o,obs(Event("cancel",(0,))),obs(Event("reject",(1,)))):t.update(v)
        self.assertEqual(t._weights,{H1:.5,H2:.5})

    def test_likelihood_bounded_and_feature_direction(self):
        self.assertEqual(features(WOOD,WHEAT,WOOD)[1],1)
        self.assertEqual(features(BRICK,WHEAT,WOOD)[1],0)
        self.assertLess(likelihood(WOOD,WHEAT,WOOD,W),likelihood(BRICK,WHEAT,WOOD,W))
        for w in (-24,24):
            self.assertGreaterEqual(likelihood(WOOD,WHEAT,WOOD,(w,)*len(W)),.08)
            self.assertLessEqual(likelihood(WOOD,WHEAT,WOOD,(w,)*len(W)),.92)
        self.assertEqual(configure({"strength":1,"weights":list(W)}),(1,W))
        for s in (True,-.1,1.1,float("inf")):
            with self.assertRaises(ValueError):configure({"strength":s,"weights":list(W)})

    def test_runtime_loads_candidate_for_each_seat(self):
        from pathlib import Path
        import json
        from planning_rejection_belief import ARCH,policy
        raw=(Path(__file__).resolve().parents[2] / 'docs')/"models"/"planning-robust-evolution-70.json"
        cfg={**json.loads(raw.read_text()),"architecture":ARCH,
             "rejection_belief":{"strength":1.,"weights":list(W)}}
        for seat in range(4):
            model=policy(100+seat,seat,cfg)
            self.assertEqual(model.tracker.seat,seat)
            self.assertEqual(model.tracker.weights,W)
