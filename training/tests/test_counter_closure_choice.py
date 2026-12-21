import unittest
from train_counter_closure_choice import choose,fit,gate


class CounterClosureChoiceTests(unittest.TestCase):
    def test_tie_keeps_own_nominee(self):
        p={"own":1,"options":[{"x":[0.],"value":1.},{"x":[0.],"value":1.}]}
        model={"center":[0.],"scale":[1.],"weights":[0.,0.]}
        self.assertEqual(choose(p,model),(1,[.5,.5]))

    def test_fit_can_prefer_closing_option_with_identical_project_value(self):
        p={"own":0,"options":[{"x":[0.],"value":1.},{"x":[1.],"value":1.}]}
        data=[dict(position=p,targets=[[0,0],[1,1]])]*10
        j,q=choose(p,fit(data))
        self.assertEqual(j,1)
        self.assertLess(q[0],q[1])

    def test_closure_increase_alone_is_not_advancement(self):
        results={"natural":[30,10,10],"own":[31,11,11],"closure":[31,20,20]}
        self.assertFalse(gate({"0":{"different":3,"results":results}}))
