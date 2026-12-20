import unittest
from train_point_recipe_option import mass


class PointRecipeOptionTest(unittest.TestCase):
    def test_joint_union_is_not_maximum_or_sum_when_overlap_exists(self):
        pay=[(0,0,0,0,0)]*11
        pay[0]=(0,0,0,2,3)
        pay[-1]=(1,1,1,1,0)
        a,b,e,i=mass((0,)*5,pay,{"city","settlement"},2)
        self.assertGreater(i,0)
        self.assertGreater(e,max(a,b))
        self.assertEqual(e,a+b-i)

    def test_mass_capped_hand_and_unavailable_recipe(self):
        self.assertEqual(mass((10,)*5,[(0,)*5]*11,{"settlement"},4),
                         [0,36**4,36**4,0])
