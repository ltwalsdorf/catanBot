from types import SimpleNamespace
import unittest
from unittest.mock import patch

import train_point_triads as job


def pair(a,b):
    return dict(actions=[[a,[0]],[b,[1]]],x=[0,0,-.2])


class PointTriadTest(unittest.TestCase):
    def test_end_nominates_point_and_nonpoint(self):
        v=SimpleNamespace(scores=[5,6,7,4],seat=0,turn=55)
        options={"end>road":pair("end","road"),"end>city":pair("end","city"),
                 "end>settlement":pair("end","settlement")}
        with patch.object(job.core,"capture",return_value=options):
            menus=job.capture(None,v,SimpleNamespace(kind="end"),99)
        self.assertEqual(set(menus),{"city/alternative","settlement/alternative"})
        self.assertEqual([a[0] for a in menus["city/alternative"]["actions"]],["end","city","road"])

    def test_does_not_count_point_and_wait_alone(self):
        v=SimpleNamespace(scores=[5,6,7,4],seat=0,turn=55)
        with patch.object(job.core,"capture",return_value={"city>end":pair("city","end")}):
            self.assertEqual(job.capture(None,v,SimpleNamespace(kind="city"),99),{})

    def test_counts_unique_boards_by_role_and_style(self):
        rows=[dict(seed=4,strict=False,menus={"city/natural":True})]*8
        c=job.coverage(rows)
        self.assertEqual(c["city"]["0/natural"],1)
        self.assertEqual(c["city"]["0/alternative"],0)
        self.assertEqual(job.supported(c,"fit"),[])


if __name__=="__main__":
    unittest.main()
