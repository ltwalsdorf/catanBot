import unittest
from copy import deepcopy
import training
import train_afterstate_persistence as t


class AfterstatePersistenceTest(unittest.TestCase):
    def setUp(self):
        self.a={"sites":"roads-and-towns","funded":[0,1,0,0],"score":6,
                "hand":[1,1,1,1,1],"development":"knight","turn":27,"paid":[0,0,1,0,1]}

    def test_inventory_change_without_recipe_change_not_material_but_not_same(self):
        b={**self.a,"hand":[1,1,1,1,0]}
        self.assertFalse(t.material(self.a,b))
        self.assertFalse(t.snapshots_equal(self.a,b))

    def test_valid_new_funded_recipe_is_material(self):
        b={**self.a,"funded":[0,1,0,1]}
        self.assertTrue(t.material(self.a,b))

    def test_reordered_payments_can_converge(self):
        b=deepcopy(self.a)
        b["paid"]=[0,0,0,1,1]
        self.assertTrue(t.snapshots_equal(self.a,b))

    def test_changed_topology_is_material_at_equal_points(self):
        b={**self.a,"sites":"changed"}
        self.assertTrue(t.material(self.a,b))
