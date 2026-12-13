from math import exp
import unittest
from planning_winning_offer import policy
from test_planning_opening_tempo import cfg
from train_joint_evolution import AXES,compare,distance,gen1,gen2

class CheckpointEvolutionTests(unittest.TestCase):
    def test_populations_deterministic_bounded_and_local_to_ordinary_weights(self):
        control=cfg()
        first=gen1(control)
        joint=gen2(control,first[-3:],first[0])
        self.assertEqual(first,gen1(control))
        self.assertEqual(joint,gen2(control,first[-3:],first[0]))
        self.assertEqual(len(first),16)
        self.assertEqual(len(joint),11)
        for name,model in first+joint:
            self.assertNotEqual(model['parameters'],control['parameters'])
            for k in model:
                if k!='parameters':self.assertEqual(model[k],control[k],name)
            for k,value in model['parameters'].items():
                self.assertGreaterEqual(value/control['parameters'][k],exp(-.47)-1e-6)
                self.assertLessEqual(value/control['parameters'][k],exp(.47)+1e-6)
            self.assertGreater(distance(model,control),0)
            actual=policy(1,0,model)
            original=policy(1,0,control)
            self.assertEqual(actual.finish,original.finish)
            self.assertEqual((actual.max_pay,actual.min_close),(original.max_pay,original.min_close))
            self.assertEqual(vars(actual.policy),model['parameters'])
        for (name,axis),(n1,m1),(n2,m2) in zip(AXES,first[::2],first[1::2]):
            for tag,model in ((n1,m1),(n2,m2)):
                self.assertIn(name,tag)
                self.assertEqual(set(axis),{k for k,v in model["parameters"].items()
                                            if v!=control["parameters"][k]})

    def test_conservative_training_floor_defeats_attractive_ordinary_rates(self):
        c=cfg();label,m=gen1(c)[0]
        mixed={"incumbent":[[2,1,4,0,24]],label:[[2,3,4,0,32]]}
        strict={"incumbent":[[3,2,4,0,27]],label:[[3,1,4,0,30]]}
        row=compare([(label,m)],(mixed,strict),c)[label]
        self.assertGreater(row["fitness"],0)
        self.assertFalse(row["eligible"])
        strict[label][0][1]=2
        self.assertTrue(compare([(label,m)],(mixed,strict),c)[label]["eligible"])
