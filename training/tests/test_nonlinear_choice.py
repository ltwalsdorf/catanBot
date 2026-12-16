from unittest import TestCase
from planning_nonlinear_choice import BASE,WIDTH,embed,predict,read

class NonlinearChoiceTest(TestCase):
    def test_random_feature_embedding_fixed(self):
        x=(.1,)*BASE
        y=embed(x)
        self.assertEqual(y,embed(x))
        self.assertEqual(y[:BASE],x)
        self.assertEqual(len(y),WIDTH)
        self.assertNotEqual(y[BASE:],embed((.2,)*BASE)[BASE:])
    def test_matched_linear_inputs_and_curve(self):
        x=(.2,)*BASE
        self.assertAlmostEqual(predict([1.]+[0.]*(WIDTH-1),x),.2)
        w=[0.]*WIDTH;w[BASE]=1.
        self.assertAlmostEqual(predict(w,x),embed(x)[BASE])
    def test_bounds(self):
        w=[0.]*WIDTH
        self.assertEqual(read(dict(weights=w,floor=.04))[1],.04)
        with self.assertRaises(ValueError):read(dict(weights=w+[0.],floor=.04))
        with self.assertRaises(ValueError):read(dict(weights=w,floor=float("inf")))
