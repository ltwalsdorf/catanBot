from types import SimpleNamespace
from unittest import TestCase
from random import Random

import training
from train_warm_policy import compatible,switch


class WarmPolicyTests(TestCase):
    def test_warm_switch_copies_config_not_mutable_state(self):
        state=object()
        actor=SimpleNamespace(policy="anchor",weights=10,cert_queue=(),tracker=state,rng=Random(5))
        new=SimpleNamespace(policy="alt",weights=20,tracker=object(),rng=Random(6))
        rng=actor.rng.getstate()
        switch(actor,new)
        self.assertEqual((actor.policy,actor.weights),("alt",20))
        self.assertIs(actor.tracker,state)
        self.assertEqual(actor.rng.getstate(),rng)
        actor.cert_queue=(object(),)
        with self.assertRaises(ValueError):
            switch(actor,new)

    def test_compatibility_includes_every_other_setting(self):
        a={"architecture":"same","parameters":{"first":1},"trade":{"g":2},"experiment":1}
        self.assertTrue(compatible(a,dict(a,parameters={"first":2},experiment=2)))
        self.assertFalse(compatible(a,dict(a,trade={"g":3})))
