import unittest
from planning_local_choice import (LINEAR,COORDS,distance,encode,linear_input,predict,read)
from planning_successor_value import FEATURES,KINDS


class LocalChoiceTests(unittest.TestCase):
    def setUp(self):
        self.z=(KINDS.index("end"),KINDS.index("buy"),*(0,)*COORDS)

    def test_one_board_cannot_vote_nine_times(self):
        repeated=[[*self.z,0,100] for _ in range(9)]
        self.assertEqual(predict("local",repeated,self.z),0.)
        # Nearby evidence across genuinely distinct boards wields majority,
        # and the prior prevents this vote from becoming a perfect prediction.
        distinct=[[*self.z,i,100] for i in range(9)]
        self.assertAlmostEqual(predict("local",distinct,self.z),9/13)

    def test_swapped_action_types_are_far_not_equal(self):
        t=(self.z[1],self.z[0],*self.z[2:])
        self.assertEqual(distance(self.z,t),28.)
        same=[[*self.z,i,25] for i in range(9)]
        swapped=[[*t,i,25] for i in range(9)]
        self.assertGreater(predict("local",same,self.z),predict("local",swapped,self.z))

    def test_encoding_is_bounded_and_shared_with_linear_control(self):
        v=[10.]*(6+2*len(FEATURES))
        z=encode("end","buy",v)
        self.assertEqual(z[:2],self.z[:2])
        self.assertEqual(z[2:],(8,)*COORDS)
        self.assertEqual(len(linear_input(z)),LINEAR)
        self.assertAlmostEqual(predict("linear",[0.]*LINEAR,z),0.)

    def test_fit_handles_fresh_tuples_and_saved_json_lists_identically(self):
        import json
        from train_local_choice import fit
        data=[dict(seed=i//2,fold="fit" if i<36 else "held",case=dict(
            features=self.z,tapes=[[7,[0,0,4,30],[i%2,0,5,31]]]*3)) for i in range(60)]
        a=fit(data)
        b=fit(json.loads(json.dumps(data)))
        self.assertEqual(a,b)
        self.assertEqual(len(a[0]["local"]),36)

    def test_checkpoint_rejects_invalid_labels_and_duplicate_action_kind(self):
        self.assertEqual(read({"mode":"local","data":[[*self.z,2,100]],"floor":.025})[0],"local")
        for row in ([*self.z,2,200],[0,0,*self.z[2:],2,0],[*self.z,False,1],[*self.z,0]):
            with self.assertRaises(ValueError):
                read({"mode":"local","data":[row],"floor":.025})

if __name__=="__main__":unittest.main()
